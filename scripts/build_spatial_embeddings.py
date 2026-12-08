"""Deterministic CPU precomputation of 3D dual-space embeddings for PhenoCel Spatial Atlas.

Reads frozen PhenoCel v0.1 context indices strictly read-only with SHA-256 verification
(``ContextIndex.from_dir(..., verify_sha256=True)``) and produces compact, reproducible
3D spatial projection JSON artifacts (~150-300 KB per context) without mutating any
frozen index artifact.

Key properties:
- Zero-GPU / Zero-PyTorch / Zero-Vector-DB: pure NumPy + SciPy (+ lazy ``umap-learn``
  only when ``--method umap`` is invoked, so this module imports and tests cleanly in
  the core ``.venv`` without ``umap-learn`` installed).
- Dual-space feature fusion: Stage 1 (0.65, row-L2-normalized sparse reciprocal-rank
  weights -> deterministic truncated SVD k=64) + Stage 2 (0.35, ``STAGE2_ZSCORE_CONTRACT``
  robust Z-score on ``float16 -> float64`` LFC -> row-L2-normalized -> deterministic
  truncated SVD k=32) -> 96-D L2-normalized manifold features.
- Mandatory A4 audit for ``k562_aligned``: checks 15-NN CRISPRi-to-drug mixing; if raw
  mixing < 0.05, evaluates intra-modality centering on the 96-D features, records both
  raw and centered quality metrics, and selects the biologically superior projection.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import scipy.linalg as linalg
import scipy.sparse as sparse
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from phenocel.index import ContextIndex, sha256_file
from phenocel.schemas import ContextId
from phenocel.scoring import STAGE2_ZSCORE_EPS, Stage2RowStats

SCHEMA_VERSION: Final[str] = "phenocel_spatial_3d_v1"
DEFAULT_INDICES_ROOT: Final[Path] = Path(".cache/indices/v0.1")
DEFAULT_OUTPUT_DIR: Final[Path] = Path("app/data/spatial_v0.1")
DEFAULT_CONTEXTS: Final[tuple[ContextId, ...]] = ("tahoe_solid", "k562_aligned")

DEFAULT_STAGE1_WEIGHT: Final[float] = 0.65
DEFAULT_STAGE2_WEIGHT: Final[float] = 0.35
DEFAULT_STAGE1_SVD_DIM: Final[int] = 64
DEFAULT_STAGE2_SVD_DIM: Final[int] = 32
DEFAULT_UMAP_METRIC: Final[str] = "cosine"
DEFAULT_UMAP_N_NEIGHBORS: Final[int] = 20
DEFAULT_UMAP_MIN_DIST: Final[float] = 0.18
DEFAULT_SEED: Final[int] = 42

CANONICAL_RADIUS_P98: Final[float] = 0.92
CANONICAL_SOFT_CLIP_LIMIT: Final[float] = 1.15
CANONICAL_DECIMALS: Final[int] = 4
CRISPR_MIXING_AUDIT_THRESHOLD: Final[float] = 0.05
ROW_NORM_EPS: Final[float] = 1e-12
STAGE2_GRAM_CHUNK_ROWS: Final[int] = 512

# Canonical 14 K562 CRISPRi Benchmark 2 queries -> canonical small-molecule inhibitors.
BENCHMARK2_SPATIAL_PAIRS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("ABL1", ("imatinib", "dasatinib", "nilotinib")),
    ("BCR", ("imatinib", "dasatinib", "nilotinib")),
    ("HDAC1", ("vorinostat", "panobinostat")),
    ("HDAC2", ("vorinostat", "panobinostat")),
    ("MTOR", ("everolimus", "sirolimus")),
    ("MYC", ("JQ1-(+)", "OTX015")),
    ("HSP90AA1", ("tanespimycin", "NVP-AUY922")),
    ("PSMB5", ("bortezomib", "carfilzomib")),
    ("TOP2A", ("etoposide", "doxorubicin")),
    ("AURKB", ("barasertib",)),
    ("DHFR", ("methotrexate",)),
    ("RRM1", ("gemcitabine", "hydroxyurea")),
    ("RRM2", ("gemcitabine", "hydroxyurea")),
    ("XPO1", ("selinexor",)),
)

VALID_MOA_GROUPS: Final[tuple[str, ...]] = (
    "crispr_knockdown",
    "kinase_signaling",
    "epigenetic_chromatin",
    "proteasome_stress",
    "cell_cycle_dna",
    "nuclear_receptor_hormone",
    "gpcr_neuro_cardio",
    "ion_channel_transporter",
    "anti_infective",
    "metabolic_immune",
    "other_or_unannotated",
)

# Priority-ordered deterministic macro-class regexes (anti-infective first so bacterial
# DNA gyrase / HIV protease / bacterial antifolate never leak into oncology/cell-cycle).
_MOA_GROUP_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "anti_infective",
        re.compile(
            r"\b(?:"
            r"bacterial|antibiotic|antibacterial|antiviral|antifungal|antimalarial|"
            r"antiprotozoal|anthelmintic|anticestodal|antiparasitic|antiseptic|"
            r"antimycobacterial|antimicrobial|anti-infective|hiv|hcv|hbv|hsv|influenza|"
            r"neuraminidase|reverse transcriptase|integrase inhibitor|beta lactamase|"
            r"viral|fungal|plasmodium|sterol demethylase|squalene epoxidase|"
            r"cell wall synthesis|dna gyrase|30s ribosomal|50s ribosomal|antifolate|"
            r"paba antagonist|membrane integrity"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "epigenetic_chromatin",
        re.compile(
            r"\b(?:"
            r"hdac|histone|bromodomain|bet|epigenetic|demethylase|methyltransferase|"
            r"sirtuin|dna methyltransferase|ezh2|dot1l|kdm|chromatin"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "proteasome_stress",
        re.compile(
            r"\b(?:"
            r"proteasome|hsp|heat shock|chaperone|ubiquitin|nedd8|apoptosis|bcl|"
            r"mcl-1|iap|caspase|mdm2|p53|exportin|xpo1|crm1|unfolded protein|"
            r"autophagy|ferroptosis|er stress"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "cell_cycle_dna",
        re.compile(
            r"\b(?:"
            r"topoisomerase|tubulin|microtubule|mitotic|kinesin|spindle|vinca|taxane|"
            r"cdk|aurora|plk|chk|wee1|atm|atr|dna synthesis|dna alkylating|"
            r"dna intercalat|dna crosslink|dna damage|dna repair|dna polymerase|"
            r"dna inhibitor|antimetabolite|ribonucleotide reductase|thymidylate synthase|"
            r"dhfr|dihydrofolate reductase|purine|pyrimidine|nucleoside analog|"
            r"parp|poly\(adp-ribose\)|survivin|cell cycle|rna polymerase"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "kinase_signaling",
        re.compile(
            r"\b(?:"
            r"kinase|vegfr|pdgfr|egfr|fgfr|erbb|her2|bcr-abl|abl|src|jak|syk|btk|"
            r"flt3|kit|met|ret|alk|braf|raf|mek|erk|mapk|pi3k|akt|mtor|pkc|pka|rock|"
            r"tgf-beta|hedgehog|smoothened|notch|wnt|phosphodiesterase|phosphatase|"
            r"matrix metalloprotease|mmp|farnesyltransferase|geranylgeranyl"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "nuclear_receptor_hormone",
        re.compile(
            r"\b(?:"
            r"glucocorticoid|estrogen|androgen|progesterone|progestogen|"
            r"mineralocorticoid|retinoid|retinoic acid|vitamin d|thyroid hormone|"
            r"ppar|nuclear receptor|aromatase|steroid|serm|selective estrogen receptor|"
            r"gnrh|gonadotropin|corticosteroid|hormone|5-alpha reductase"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "ion_channel_transporter",
        re.compile(
            r"\b(?:"
            r"calcium channel|sodium channel|potassium channel|chloride channel|"
            r"ion channel|channel blocker|channel opener|channel modulator|"
            r"channel activator|atpase|proton pump|cotransporter|symporter|antiporter|"
            r"transporter|reuptake inhibitor|ssri|snri|local anesthetic|"
            r"general anesthetic|anesthetic|gaba|benzodiazepine|nicotinic|glutamate|"
            r"nmda|ampa|diuretic|carbonic anhydrase|aquaporin"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "gpcr_neuro_cardio",
        re.compile(
            r"\b(?:"
            r"adrenergic|dopamine|serotonin|histamine|antihistamine|acetylcholine|"
            r"cholinergic|muscarinic|acetylcholinesterase|cholinesterase|monoamine|"
            r"opioid|cannabinoid|adenosine|purinergic|melatonin|neurokinin|tachykinin|"
            r"oxytocin|vasopressin|orexin|sigma receptor|angiotensin|renin|aldosterone|"
            r"endothelin|prostanoid|prostacyclin|thromboxane|vasodilator|"
            r"vasoconstrictor|antiarrhythmic|antihypertensive|beta-blocker|"
            r"alpha-blocker|gpcr|guanylate cyclase|nitric oxide|bradykinin|cgrp|"
            r"calcitonin|somatostatin|chemokine|anticonvulsant|antiepileptic|"
            r"antipsychotic|antidepressant|anxiolytic|sedative|hypnotic|"
            r"muscle relaxant|neuromuscular|analgesic|antitussive"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "metabolic_immune",
        re.compile(
            r"\b(?:"
            r"cyclooxygenase|cox|nsaid|anti-inflammatory|immunosuppressant|"
            r"immunomodulator|cytokine|interleukin|interferon|tnf|complement|"
            r"leukotriene|lipoxygenase|hmgcr|statin|cholesterol|lipid|triglyceride|"
            r"insulin|dipeptidyl peptidase|dpp-4|glp-1|sulfonylurea|biguanide|"
            r"alpha-glucosidase|metabolic|cytochrome p450|cyp|antioxidant|"
            r"free radical|vitamin|coagulation|thrombin|factor xa|anticoagulant|"
            r"antiplatelet|platelet|p2y|fibrinolytic|bone resorption|xanthine oxidase|"
            r"uric|gout|bile acid|lipase|glucosidase|glucokinase|amylin|thyroid|"
            r"allergy|mast cell"
            r")\b",
            flags=re.IGNORECASE,
        ),
    ),
)


def assign_moa_group(modality: str, moa: str | None) -> str:
    """Assign a deterministic macro-class label from ``modality`` and ``moa``."""
    if modality == "crispr_knockdown":
        return "crispr_knockdown"
    if moa is None:
        return "other_or_unannotated"
    cleaned = moa.strip()
    if not cleaned:
        return "other_or_unannotated"
    for label, pattern in _MOA_GROUP_PATTERNS:
        if pattern.search(cleaned) is not None:
            return label
    return "other_or_unannotated"


def _clamp_svd_dim(requested: int, n_rows: int, n_cols: int) -> int:
    """Clamp SVD dimension to ``min(requested, M - 2, G - 1)`` safely for small indices."""
    if requested < 1:
        raise ValueError(f"SVD dimension must be >= 1 (got {requested})")
    max_rows = (n_rows - 2) if n_rows > 2 else n_rows
    max_cols = (n_cols - 1) if n_cols > 1 else n_cols
    return max(1, min(int(requested), int(max_rows), int(max_cols)))


def _enforce_deterministic_sign(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ensure largest-magnitude entry in each column is non-negative (deterministic tie-break)."""
    out = np.array(mat, dtype=np.float64, copy=True)
    if out.ndim != 2 or out.shape[0] == 0:
        return out
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        max_idx = int(np.argmax(np.abs(col)))
        if col[max_idx] < 0.0:
            out[:, col_idx] = -col
    return out


def row_l2_normalize_dense(
    mat: NDArray[np.float64],
    *,
    eps: float = ROW_NORM_EPS,
) -> NDArray[np.float64]:
    """L2-normalize each row of a dense 2D array (zero rows remain zero)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D dense matrix, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr, dtype=np.float64)
    nonzero = (norms > eps).ravel()
    if bool(np.any(nonzero)):
        out[nonzero] = arr[nonzero] / norms[nonzero]
    return out


def row_l2_normalize_sparse(
    mat: sparse.csr_matrix,
    *,
    eps: float = ROW_NORM_EPS,
) -> sparse.csr_matrix:
    """L2-normalize each row of a CSR sparse matrix in float64 (zero rows remain zero)."""
    csr = mat.tocsr().astype(np.float64, copy=True)
    sq_sums = np.asarray(csr.power(2).sum(axis=1), dtype=np.float64).ravel()
    norms = np.sqrt(np.maximum(0.0, sq_sums))
    inv_norms = np.where(norms > eps, 1.0 / norms, 0.0)
    row_counts = np.diff(csr.indptr)
    if csr.nnz > 0:
        csr.data *= np.repeat(inv_norms, row_counts)
    return csr


def _svd_scores_from_gram(gram: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """Compute exact deterministic top-k left singular scores ``U_k * S_k`` from ``X @ X.T``."""
    m = int(gram.shape[0])
    sym = 0.5 * (gram + gram.T)
    if not bool(np.all(np.isfinite(sym))):
        raise ValueError("Gram matrix contains non-finite values")
    lo = max(0, m - k)
    evals, evecs = linalg.eigh(sym, subset_by_index=[lo, m - 1])
    evals = np.asarray(evals[::-1], dtype=np.float64)
    evecs = np.asarray(evecs[:, ::-1], dtype=np.float64)
    singular_vals = np.sqrt(np.maximum(evals, 0.0))
    u_signed = _enforce_deterministic_sign(evecs)
    return (u_signed * singular_vals[None, :]).astype(np.float64, copy=False)


def deterministic_truncated_svd(
    mat: NDArray[np.float64] | sparse.spmatrix,
    n_components: int,
) -> NDArray[np.float64]:
    """Compute strictly deterministic truncated SVD scores ``U_k * S_k`` for ``(M, G)``."""
    m, g = int(mat.shape[0]), int(mat.shape[1])
    k = _clamp_svd_dim(n_components, m, g)
    if m <= g:
        if sparse.issparse(mat):
            csr = cast(sparse.spmatrix, mat).tocsr().astype(np.float64, copy=False)
            gram = (csr @ csr.T).toarray().astype(np.float64, copy=False)
        else:
            dense = np.asarray(mat, dtype=np.float64)
            gram = dense @ dense.T
        return _svd_scores_from_gram(gram, k)

    dense = (
        cast(sparse.spmatrix, mat).toarray().astype(np.float64, copy=False)
        if sparse.issparse(mat)
        else np.asarray(mat, dtype=np.float64)
    )
    u, s, _ = np.linalg.svd(dense, full_matrices=False)
    u_k = _enforce_deterministic_sign(u[:, :k])
    s_k = np.asarray(s[:k], dtype=np.float64)
    return (u_k * s_k[None, :]).astype(np.float64, copy=False)


def _stage2_svd_scores(
    index: ContextIndex,
    k2: int,
    *,
    chunk_rows: int = STAGE2_GRAM_CHUNK_ROWS,
) -> NDArray[np.float64]:
    """Compute Stage 2 robust-Z -> row-L2-normalized -> deterministic SVD without full F64 copy."""
    m = index.n_perturbations
    g = index.n_genes

    z_contract = index.manifest.get("stage2_zscore_contract")
    if isinstance(z_contract, Mapping) and "eps" in z_contract:
        eps_val = float(z_contract["eps"])
    else:
        eps_val = STAGE2_ZSCORE_EPS

    stats_cache = Stage2RowStats(index, eps=eps_val)
    medians, scales, is_consts = stats_cache.ensure_all()
    stage2_lfc = index.stage2_lfc

    def _normalized_block(start: int, end: int) -> NDArray[np.float64]:
        sub_f64 = np.asarray(stage2_lfc[start:end], dtype=np.float64)
        z_sub = (sub_f64 - medians[start:end, None]) / scales[start:end, None]
        const_slice = is_consts[start:end]
        if bool(np.any(const_slice)):
            z_sub[const_slice] = 0.0
        return row_l2_normalize_dense(z_sub)

    if m > g:
        full_norm = _normalized_block(0, m)
        return deterministic_truncated_svd(full_norm, k2)

    step = max(1, int(chunk_rows))
    if m <= step:
        block = _normalized_block(0, m)
        return _svd_scores_from_gram(block @ block.T, k2)

    gram = np.zeros((m, m), dtype=np.float64)
    bounds = [(start, min(m, start + step)) for start in range(0, m, step)]
    for i_idx, (i0, i1) in enumerate(bounds):
        block_i = _normalized_block(i0, i1)
        gram[i0:i1, i0:i1] = block_i @ block_i.T
        for j0, j1 in bounds[i_idx + 1 :]:
            block_j = _normalized_block(j0, j1)
            cross = block_i @ block_j.T
            gram[i0:i1, j0:j1] = cross
            gram[j0:j1, i0:i1] = cross.T
    return _svd_scores_from_gram(gram, k2)


def compute_dual_features(
    index: ContextIndex,
    *,
    stage1_weight: float = DEFAULT_STAGE1_WEIGHT,
    stage2_weight: float = DEFAULT_STAGE2_WEIGHT,
    stage1_svd_dim: int = DEFAULT_STAGE1_SVD_DIM,
    stage2_svd_dim: int = DEFAULT_STAGE2_SVD_DIM,
) -> tuple[NDArray[np.float64], int, int]:
    """Compute strictly deterministic L2-normalized dual-space SVD features ``(M, k1 + k2)``."""
    m = index.n_perturbations
    g = index.n_genes
    k1 = _clamp_svd_dim(stage1_svd_dim, m, g)
    k2 = _clamp_svd_dim(stage2_svd_dim, m, g)

    # Stage 1: row-L2-normalized (M x G) sparse reciprocal-rank matrix -> SVD(k1).
    stage1_norm = row_l2_normalize_sparse(index.stage1_csc.tocsr())
    f1 = deterministic_truncated_svd(stage1_norm, k1)
    del stage1_norm

    # Stage 2: STAGE2_ZSCORE_CONTRACT robust Z-score -> row-L2-normalized -> SVD(k2).
    f2 = _stage2_svd_scores(index, k2)

    fused = np.hstack([float(stage1_weight) * f1, float(stage2_weight) * f2])
    dual_features = row_l2_normalize_dense(fused)
    if not bool(np.all(np.isfinite(dual_features))):
        raise ValueError("Computed dual-space features contain non-finite values")
    return dual_features, k1, k2


def apply_intra_modality_centering(
    features: NDArray[np.float64],
    modalities: Sequence[str],
) -> NDArray[np.float64]:
    """Center features separately per modality and re-L2-normalize rows."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(modalities):
        raise ValueError(
            f"features shape {arr.shape} incompatible with {len(modalities)} modality labels"
        )
    centered = arr.copy()
    mod_arr = np.asarray(list(modalities), dtype=object)
    for mod in dict.fromkeys(modalities):
        mask = mod_arr == mod
        if int(np.sum(mask)) > 0:
            sub = centered[mask]
            centered[mask] = sub - np.mean(sub, axis=0, keepdims=True)
    return row_l2_normalize_dense(centered)


def project_umap_3d(
    features: NDArray[np.float64],
    *,
    metric: str = DEFAULT_UMAP_METRIC,
    n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    min_dist: float = DEFAULT_UMAP_MIN_DIST,
    seed: int = DEFAULT_SEED,
) -> tuple[NDArray[np.float64], str]:
    """Project dual-space features to 3D via lazy-imported deterministic ``umap-learn``."""
    import umap  # Lazy import: keeps module importable without umap-learn installed.

    m = int(features.shape[0])
    eff_neighbors = max(2, min(int(n_neighbors), m - 1))
    reducer = umap.UMAP(
        n_components=3,
        metric=metric,
        n_neighbors=eff_neighbors,
        min_dist=float(min_dist),
        random_state=int(seed),
        n_jobs=1,
    )
    coords = np.asarray(reducer.fit_transform(features), dtype=np.float64)
    if coords.shape != (m, 3) or not bool(np.all(np.isfinite(coords))):
        raise ValueError(f"UMAP returned invalid 3D embedding shape/values: {coords.shape}")
    umap_ver = str(getattr(umap, "__version__", "unknown"))
    return coords, umap_ver


def project_svd_3d(features: NDArray[np.float64]) -> NDArray[np.float64]:
    """Deterministic Zero-UMAP 3D projection via centered SVD (fallback & unit-test path)."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {arr.shape}")
    m = int(arr.shape[0])
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    n_avail = min(3, int(s.size))
    out = np.zeros((m, 3), dtype=np.float64)
    if n_avail > 0:
        u_signed = _enforce_deterministic_sign(u[:, :n_avail])
        out[:, :n_avail] = u_signed * s[:n_avail][None, :]
    return out


def canonicalize_coords_3d(
    coords: NDArray[np.float64],
    *,
    target_p98: float = CANONICAL_RADIUS_P98,
    clip_limit: float = CANONICAL_SOFT_CLIP_LIMIT,
    decimals: int = CANONICAL_DECIMALS,
) -> NDArray[np.float64]:
    """Canonicalize 3D coordinates: median-center, SVD axis-align, P98=0.92, C1 soft-clip."""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected (M, 3) coordinate array, got shape {arr.shape}")
    if arr.shape[0] == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Coordinate array must be non-empty and finite")
    if target_p98 <= 0.0 or clip_limit <= target_p98:
        raise ValueError(
            f"Require 0 < target_p98 < clip_limit (got {target_p98}, {clip_limit})"
        )

    # 1. Center at coordinate median.
    centered = arr - np.median(arr, axis=0, keepdims=True)

    # 2. Align principal axes via SVD with deterministic sign convention.
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    aligned = _enforce_deterministic_sign(centered @ vt.T)

    # 3. Scale 98th-percentile Euclidean radius to target_p98 (0.92).
    radii = np.linalg.norm(aligned, axis=1)
    r98 = float(np.percentile(radii, 98))
    scaled = aligned * (float(target_p98) / r98) if r98 > ROW_NORM_EPS else aligned.copy()

    # 4. C1-smooth monotonic soft-clip to [-clip_limit, clip_limit] leaving |v| <= target_p98 exact.
    margin = float(clip_limit) - float(target_p98)
    abs_v = np.abs(scaled)
    excess = np.maximum(0.0, abs_v - float(target_p98))
    soft = np.where(
        abs_v <= float(target_p98),
        scaled,
        np.sign(scaled) * (float(target_p98) + margin * np.tanh(excess / margin)),
    )
    clipped = np.clip(soft, -float(clip_limit), float(clip_limit))

    # 5. Round cleanly and eliminate -0.0.
    rounded = np.round(clipped, int(decimals)).astype(np.float64, copy=False)
    rounded[rounded == 0.0] = 0.0
    if not bool(np.all(np.isfinite(rounded))):
        raise ValueError("Canonicalized coordinates contain non-finite values")
    return rounded


def compute_quality_metrics(
    coords: NDArray[np.float64],
    index: ContextIndex,
    *,
    k_neighbors: int = 15,
) -> dict[str, Any]:
    """Evaluate 3D Euclidean neighborhood fidelity (MoA enrichment, CRISPR mixing, B2 rank)."""
    pts = np.asarray(coords, dtype=np.float64)
    m = index.n_perturbations
    if pts.shape != (m, 3) or not bool(np.all(np.isfinite(pts))):
        raise ValueError(f"Expected finite ({m}, 3) coords, got {pts.shape}")

    meta = index.metadata

    # 1. MoA 15-NN hit rate & exact analytical random baseline among core_clinical small molecules.
    core_rows: list[int] = [
        i
        for i in range(m)
        if meta.modality[i] == "small_molecule" and meta.inclusion_tier[i] == "core_clinical"
    ]
    core_moas: list[str | None] = [
        (meta.moa[i].strip() if (meta.moa[i] is not None and meta.moa[i].strip()) else None)
        for i in core_rows
    ]
    moa_counts: Counter[str] = Counter(moa for moa in core_moas if moa is not None)
    eligible_local: list[int] = [
        local_idx
        for local_idx, moa in enumerate(core_moas)
        if moa is not None and moa_counts[moa] >= 2
    ]

    n_core = len(core_rows)
    if eligible_local and n_core >= 2:
        k_moa = min(int(k_neighbors), n_core - 1)
        core_pts = pts[np.asarray(core_rows, dtype=np.int64)]
        tree_core = cKDTree(core_pts)
        q_idx_arr = np.asarray(eligible_local, dtype=np.int64)
        _, nn_indices = tree_core.query(core_pts[q_idx_arr], k=k_moa + 1)
        if nn_indices.ndim == 1:
            nn_indices = nn_indices[:, None]

        hit_rates: list[float] = []
        null_rates: list[float] = []
        for pos, local_q in enumerate(eligible_local):
            q_moa = core_moas[local_q]
            assert q_moa is not None
            # Exclude self explicitly (robust against identical-coordinate ties).
            nbrs = [int(n) for n in nn_indices[pos] if int(n) != local_q][:k_moa]
            if not nbrs:
                continue
            matches = sum(1 for n in nbrs if core_moas[n] == q_moa)
            hit_rates.append(matches / len(nbrs))
            null_rates.append((moa_counts[q_moa] - 1) / (n_core - 1))

        knn15_same_moa_hit_rate = float(np.mean(hit_rates)) if hit_rates else 0.0
        random_moa_baseline = float(np.mean(null_rates)) if null_rates else 0.0
        moa_enrichment_fold = (
            float(knn15_same_moa_hit_rate / random_moa_baseline)
            if random_moa_baseline > 0.0
            else 0.0
        )
    else:
        knn15_same_moa_hit_rate = 0.0
        random_moa_baseline = 0.0
        moa_enrichment_fold = 0.0

    # 2. CRISPRi-to-drug 15-NN mixing (k562_aligned / mixed-modality contexts only).
    crispr_rows = [i for i in range(m) if meta.modality[i] == "crispr_knockdown"]
    drug_rows = [i for i in range(m) if meta.modality[i] == "small_molecule"]
    crispr_drug_mixing_knn15: float | None = None
    if crispr_rows and drug_rows and m >= 2:
        k_mix = min(int(k_neighbors), m - 1)
        tree_all = cKDTree(pts)
        c_arr = np.asarray(crispr_rows, dtype=np.int64)
        _, all_nn = tree_all.query(pts[c_arr], k=k_mix + 1)
        if all_nn.ndim == 1:
            all_nn = all_nn[:, None]
        is_drug = np.asarray([mod == "small_molecule" for mod in meta.modality], dtype=np.bool_)
        mix_fracs: list[float] = []
        for pos, row_c in enumerate(crispr_rows):
            nbrs = [int(n) for n in all_nn[pos] if int(n) != row_c][:k_mix]
            if nbrs:
                mix_fracs.append(float(np.mean(is_drug[np.asarray(nbrs, dtype=np.int64)])))
        crispr_drug_mixing_knn15 = float(np.mean(mix_fracs)) if mix_fracs else 0.0

    # 3. Benchmark 2 median 3D spatial rank (1-indexed among all small_molecule points).
    k562_b2_median_spatial_rank: float | None = None
    if crispr_rows and drug_rows:
        drug_arr = np.asarray(drug_rows, dtype=np.int64)
        drug_pts = pts[drug_arr]
        drug_row_to_pos = {int(r): pos for pos, r in enumerate(drug_rows)}

        best_ranks: list[int] = []
        for gene, inhibitors in BENCHMARK2_SPATIAL_PAIRS:
            try:
                q_row = index.crispr_row(gene)
            except (KeyError, ValueError):
                continue
            inhib_positions: list[int] = []
            for drug_name in inhibitors:
                try:
                    d_row = index.resolve(drug_name, modality="small_molecule")
                except (KeyError, ValueError):
                    continue
                if d_row in drug_row_to_pos:
                    inhib_positions.append(drug_row_to_pos[d_row])
            if not inhib_positions:
                continue

            dists = np.linalg.norm(drug_pts - pts[q_row][None, :], axis=1)
            order = np.lexsort((drug_arr, dists))
            ranks = np.empty(len(drug_rows), dtype=np.int64)
            ranks[order] = np.arange(1, len(drug_rows) + 1, dtype=np.int64)
            best_ranks.append(int(min(ranks[p] for p in inhib_positions)))

        if best_ranks:
            k562_b2_median_spatial_rank = float(np.median(np.asarray(best_ranks, dtype=np.float64)))

    def _r6(val: float | None) -> float | None:
        if val is None:
            return None
        if not math.isfinite(val):
            raise ValueError(f"Non-finite quality metric encountered: {val!r}")
        return round(float(val), 6)

    return {
        "knn15_same_moa_hit_rate": _r6(knn15_same_moa_hit_rate),
        "random_moa_baseline": _r6(random_moa_baseline),
        "moa_enrichment_fold": _r6(moa_enrichment_fold),
        "crispr_drug_mixing_knn15": _r6(crispr_drug_mixing_knn15),
        "k562_b2_median_spatial_rank": (
            round(float(k562_b2_median_spatial_rank), 2)
            if k562_b2_median_spatial_rank is not None
            else None
        ),
    }


def _select_modality_centering(
    raw_metrics: Mapping[str, Any],
    centered_metrics: Mapping[str, Any],
) -> Literal["none", "intra_modality_centered"]:
    """Select centered vs raw projection based on CRISPR-drug mixing, B2 rank, and MoA fold."""
    raw_mix = float(raw_metrics.get("crispr_drug_mixing_knn15") or 0.0)
    cen_mix = float(centered_metrics.get("crispr_drug_mixing_knn15") or 0.0)
    if cen_mix <= raw_mix:
        return "none"

    raw_b2 = raw_metrics.get("k562_b2_median_spatial_rank")
    cen_b2 = centered_metrics.get("k562_b2_median_spatial_rank")
    b2_ok = True
    if raw_b2 is not None and cen_b2 is not None:
        b2_ok = float(cen_b2) <= float(raw_b2) * 1.05

    raw_moa = float(raw_metrics.get("moa_enrichment_fold") or 0.0)
    cen_moa = float(centered_metrics.get("moa_enrichment_fold") or 0.0)
    moa_ok = (cen_moa >= raw_moa * 0.90) if raw_moa > 0.0 else True

    return "intra_modality_centered" if (b2_ok and moa_ok) else "none"


def build_spatial_payload(
    index: ContextIndex,
    *,
    method: Literal["umap", "svd3d"] = "umap",
    seed: int = DEFAULT_SEED,
    stage1_weight: float = DEFAULT_STAGE1_WEIGHT,
    stage2_weight: float = DEFAULT_STAGE2_WEIGHT,
    stage1_svd_dim: int = DEFAULT_STAGE1_SVD_DIM,
    stage2_svd_dim: int = DEFAULT_STAGE2_SVD_DIM,
    metric: str = DEFAULT_UMAP_METRIC,
    n_neighbors: int = DEFAULT_UMAP_N_NEIGHBORS,
    min_dist: float = DEFAULT_UMAP_MIN_DIST,
) -> dict[str, Any]:
    """Compute the complete canonical 3D spatial embedding payload for ``index``."""
    if method not in ("umap", "svd3d"):
        raise ValueError(f"Unsupported projection method {method!r}; expected 'umap' or 'svd3d'")

    source_manifest_sha256 = sha256_file(index.context_dir / "manifest.json")
    dual_features, eff_k1, eff_k2 = compute_dual_features(
        index,
        stage1_weight=stage1_weight,
        stage2_weight=stage2_weight,
        stage1_svd_dim=stage1_svd_dim,
        stage2_svd_dim=stage2_svd_dim,
    )

    def _project(feats: NDArray[np.float64]) -> tuple[NDArray[np.float64], str | None]:
        if method == "umap":
            raw_c, umap_ver = project_umap_3d(
                feats,
                metric=metric,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                seed=seed,
            )
            return canonicalize_coords_3d(raw_c), umap_ver
        return canonicalize_coords_3d(project_svd_3d(feats)), None

    selected_coords, umap_version = _project(dual_features)
    raw_metrics = compute_quality_metrics(selected_coords, index)
    selected_metrics = dict(raw_metrics)
    modality_centering: Literal["none", "intra_modality_centered"] = "none"
    raw_vs_centered_audit: dict[str, Any] | None = None

    # Mandatory A4 audit for mixed-modality contexts (k562_aligned).
    raw_mixing = raw_metrics.get("crispr_drug_mixing_knn15")
    if (
        index.n_crispr > 0
        and index.n_drugs > 0
        and raw_mixing is not None
        and float(raw_mixing) < CRISPR_MIXING_AUDIT_THRESHOLD
    ):
        centered_features = apply_intra_modality_centering(
            dual_features,
            index.metadata.modality,
        )
        centered_coords, _ = _project(centered_features)
        centered_metrics = compute_quality_metrics(centered_coords, index)
        modality_centering = _select_modality_centering(raw_metrics, centered_metrics)
        raw_vs_centered_audit = {
            "threshold_crispr_drug_mixing_knn15": CRISPR_MIXING_AUDIT_THRESHOLD,
            "selected": modality_centering,
            "raw": dict(raw_metrics),
            "intra_modality_centered": dict(centered_metrics),
        }
        if modality_centering == "intra_modality_centered":
            selected_coords = centered_coords
            selected_metrics = dict(centered_metrics)

    meta = index.metadata
    moa_groups = [
        assign_moa_group(meta.modality[i], meta.moa[i])
        for i in range(index.n_perturbations)
    ]

    algorithm = "dual_svd_umap_3d" if method == "umap" else "dual_svd_3d"
    quality_block: dict[str, Any] = {
        "knn15_same_moa_hit_rate": selected_metrics["knn15_same_moa_hit_rate"],
        "random_moa_baseline": selected_metrics["random_moa_baseline"],
        "moa_enrichment_fold": selected_metrics["moa_enrichment_fold"],
        "crispr_drug_mixing_knn15": selected_metrics["crispr_drug_mixing_knn15"],
        "k562_b2_median_spatial_rank": selected_metrics["k562_b2_median_spatial_rank"],
        "raw_vs_centered_audit": raw_vs_centered_audit,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "context_id": index.context_id,
        "index_version": index.index_version,
        "source_manifest_sha256": source_manifest_sha256,
        "algorithm": algorithm,
        "params": {
            "stage1_weight": float(stage1_weight),
            "stage2_weight": float(stage2_weight),
            "stage1_svd_dim": int(eff_k1),
            "stage2_svd_dim": int(eff_k2),
            "metric": str(metric),
            "n_neighbors": int(n_neighbors),
            "min_dist": float(min_dist),
            "random_state": int(seed),
            "modality_centering": modality_centering,
            "umap_version": umap_version,
        },
        "n_points": int(index.n_perturbations),
        "quality_metrics": quality_block,
        "perturbation_ids": list(meta.perturbation_id),
        "x": [float(v) for v in selected_coords[:, 0]],
        "y": [float(v) for v in selected_coords[:, 1]],
        "z": [float(v) for v in selected_coords[:, 2]],
        "moa_group": moa_groups,
    }


def compute_svd3d_fallback(
    index: ContextIndex,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute a lightweight Zero-UMAP SVD-3D spatial payload matching the v1 schema."""
    return build_spatial_payload(index, method="svd3d", seed=seed)


def write_spatial_json(payload: Mapping[str, Any], output_path: Path) -> int:
    """Serialize spatial payload strictly without NaN/Inf, compact JSON, pure LF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    output_path.write_text(serialized + "\n", encoding="utf-8", newline="\n")
    return int(output_path.stat().st_size)


def _parse_contexts(raw: str) -> tuple[ContextId, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("--contexts must specify at least one context id")
    out: list[ContextId] = []
    for item in items:
        if item not in ("tahoe_solid", "k562_aligned"):
            raise ValueError(
                f"Unsupported context_id {item!r}; expected 'tahoe_solid' or 'k562_aligned'"
            )
        ctx = cast(ContextId, item)
        if ctx not in out:
            out.append(ctx)
    return tuple(out)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser for ``scripts/build_spatial_embeddings.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Precompute deterministic 3D dual-space embeddings for PhenoCel Spatial Atlas."
        )
    )
    parser.add_argument(
        "--indices-root",
        type=Path,
        default=DEFAULT_INDICES_ROOT,
        help="Directory containing context subdirectories (default: .cache/indices/v0.1).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for spatial JSON artifacts (default: app/data/spatial_v0.1).",
    )
    parser.add_argument(
        "--contexts",
        type=str,
        default=",".join(DEFAULT_CONTEXTS),
        help="Comma-separated context IDs (default: tahoe_solid,k562_aligned).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=("umap", "svd3d"),
        default="umap",
        help="3D projection method (default: umap).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: verify frozen indices, compute 3D embeddings, and write JSON."""
    args = build_arg_parser().parse_args(argv)
    contexts = _parse_contexts(args.contexts)
    method = cast(Literal["umap", "svd3d"], args.method)
    indices_root: Path = args.indices_root
    output_dir: Path = args.output_dir

    for ctx_id in contexts:
        ctx_dir = indices_root / ctx_id
        t0 = time.perf_counter()
        with ContextIndex.from_dir(
            ctx_dir,
            expected_context_id=ctx_id,
            verify_sha256=True,
        ) as idx:
            payload = build_spatial_payload(idx, method=method, seed=int(args.seed))
        out_path = output_dir / f"{ctx_id}_spatial_3d.json"
        size_bytes = write_spatial_json(payload, out_path)
        elapsed_s = time.perf_counter() - t0
        qm = payload["quality_metrics"]
        params = payload["params"]
        print(
            f"[{ctx_id}] wrote {out_path} ({size_bytes:,} bytes, {elapsed_s:.2f}s) | "
            f"alg={payload['algorithm']} centering={params['modality_centering']} | "
            f"moa_hit15={qm['knn15_same_moa_hit_rate']:.4f} "
            f"(baseline={qm['random_moa_baseline']:.4f}, fold={qm['moa_enrichment_fold']:.2f}x) | "
            f"crispr_mix15={qm['crispr_drug_mixing_knn15']} | "
            f"b2_med_rank={qm['k562_b2_median_spatial_rank']}"
        )
        if qm["raw_vs_centered_audit"] is not None:
            audit = qm["raw_vs_centered_audit"]
            print(
                f"  [A4 audit] raw={audit['raw']} | "
                f"centered={audit['intra_modality_centered']} | "
                f"selected={audit['selected']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
