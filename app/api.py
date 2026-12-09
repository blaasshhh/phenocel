"""Thin, stateless Zero-GPU FastAPI backend for PhenoCel Spatial Atlas.

Delegates 100% of scoring, calibration, guardrails, and HTML reporting to
``PhenoCelService``, ``phenocel.scoring.guardrails.target_specificity``, and
``phenocel.reports.html_export.build_html_report``.

Invariants:
- Zero ``torch``, zero ``transformers``, zero vector DBs, zero user auth.
- Never mutates frozen ``v0.1`` index artifacts.
- Preserves ``ProvenanceBlock``, ``ToxicityAlert``, promiscuity metadata,
  Mode C basal soft-clamp diagnostics, and Research-Use-Only notices.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from phenocel import __version__ as PHENOCEL_VERSION
from phenocel.index import (
    ENV_INDEX_ROOT,
    VALID_CONTEXT_IDS,
    ContextIndex,
    IndexIntegrityError,
    IndexNotAvailableError,
    IndexRegistry,
    sha256_file,
)
from phenocel.mcp.service import PhenoCelService
from phenocel.reports.html_export import build_html_report, build_stringdb_url
from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    RESEARCH_USE_ONLY_NOTICE,
    ContextId,
    DecoderName,
    ExplainMatchResponse,
    Modality,
    ProvenanceBlock,
    QuantizationType,
    ScreeningResponse,
    SearchDiagnosticsModel,
    SimulationResponse,
)
from phenocel.scoring.guardrails import (
    PROMISCUITY_ALERT_THRESHOLD,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    target_specificity,
)
from phenocel.scoring.types import Direction, RankMetric, TargetDirection

logger = logging.getLogger("phenocel.spatial_atlas")

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DEFAULT_SPATIAL_DIR: Final[Path] = REPO_ROOT / "app" / "data" / "spatial_v0.1"
DEFAULT_BENCHMARKS_PATH: Final[Path] = REPO_ROOT / "benchmarks" / "results_v0.1.json"
DEFAULT_COHORTS_PATH: Final[Path] = REPO_ROOT / "benchmarks" / "s3c_mode_b_cohorts_v0.1.json"
DEFAULT_DIST_DIR: Final[Path] = REPO_ROOT / "app" / "web" / "dist"

MAX_EXPORT_HTML_BYTES: Final[int] = 2 * 1024 * 1024  # 2 MiB hard streaming cap (A5b)
MAX_GENE_LIST_LEN: Final[int] = 5_000
MAX_LFC_MAP_LEN: Final[int] = 25_000
MAX_TARGET_GENES: Final[int] = 20
DISEASE_POLE_RADIUS: Final[float] = 1.12
DISEASE_POLE_MIN_MIMICS: Final[int] = 5
DISEASE_POLE_MIMIC_TAU_THRESHOLD: Final[float] = 30.0
DISEASE_POLE_DISCLOSURE: Final[str] = (
    "Approximate connectivity-weighted 3D projection for visual orientation (not a UMAP refit)."
)
DEFAULT_CORS_ORIGINS: Final[tuple[str, ...]] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
SECURITY_CSP_VALUE: Final[str] = (
    "frame-ancestors 'self' https://huggingface.co https://*.hf.space"
)

_SAFE_FILENAME_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]{1,80}\.html$")
_STRICT_REQ_CONFIG: Final[ConfigDict] = ConfigDict(
    frozen=True,
    extra="forbid",
    allow_inf_nan=False,
)


# ---------------------------------------------------------------------------
# Strict Request Schemas
# ---------------------------------------------------------------------------


def _clean_non_blank(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def _validate_lfc_map(lfc_map: dict[str, float] | None) -> dict[str, float] | None:
    if lfc_map is None:
        return None
    if not lfc_map:
        raise ValueError("lfc_map must be non-empty when provided")
    if len(lfc_map) > MAX_LFC_MAP_LEN:
        raise ValueError(
            f"lfc_map exceeds maximum allowed size of {MAX_LFC_MAP_LEN} entries "
            f"(got {len(lfc_map)})"
        )
    for raw_gene, raw_val in lfc_map.items():
        if not str(raw_gene).strip():
            raise ValueError("lfc_map keys must be non-empty gene symbols")
        if isinstance(raw_val, bool) or not math.isfinite(float(raw_val)):
            raise ValueError(f"lfc_map value for {raw_gene!r} must be a finite float")
    return lfc_map


def _default_modalities() -> list[Modality]:
    return ["small_molecule"]


class SearchRequest(BaseModel):
    """Mode A phenocopy / antagonist search request."""

    model_config = _STRICT_REQ_CONFIG

    context_id: ContextId = "k562_aligned"
    gene_symbol: str | None = None
    perturbation_id: str | None = None
    direction: Direction = "mimic"
    top_k: int = Field(default=25, ge=1, le=200)
    rank_metric: RankMetric = "stage1_xsum"
    top_n: Literal[100, 150] = 150
    strict_sign: bool = True
    max_promiscuity: float | None = Field(default=None, ge=0.0, le=1.0)
    modalities: list[Modality] | None = Field(default_factory=_default_modalities)
    clinical_phases: list[str] | None = None
    exclude_high_toxicity: bool = False
    max_matched_genes: int = Field(default=50, ge=0, le=500)

    @model_validator(mode="after")
    def _validate_query_source(self) -> SearchRequest:
        has_gene = self.gene_symbol is not None
        has_pid = self.perturbation_id is not None
        if has_gene == has_pid:
            raise ValueError("Provide exactly one of 'gene_symbol' or 'perturbation_id'.")
        if self.gene_symbol is not None:
            _clean_non_blank(self.gene_symbol, "gene_symbol")
        if self.perturbation_id is not None:
            _clean_non_blank(self.perturbation_id, "perturbation_id")
        return self


class ReverseRequest(BaseModel):
    """Mode B disease signature reversal request."""

    model_config = _STRICT_REQ_CONFIG

    context_id: ContextId | None = None
    cohort_id: str | None = None
    up_genes: list[str] | None = Field(default=None, max_length=MAX_GENE_LIST_LEN)
    down_genes: list[str] | None = Field(default=None, max_length=MAX_GENE_LIST_LEN)
    lfc_map: dict[str, float] | None = None
    direction: Direction = "reverse"
    top_k: int = Field(default=25, ge=1, le=200)
    rank_metric: RankMetric = "stage1_xsum"
    top_n: Literal[100, 150] = 150
    strict_sign: bool = True
    max_promiscuity: float | None = Field(default=None, ge=0.0, le=1.0)
    modalities: list[Modality] | None = Field(default_factory=_default_modalities)
    clinical_phases: list[str] | None = None
    exclude_high_toxicity: bool = False
    max_matched_genes: int = Field(default=50, ge=0, le=500)
    include_cross_lineage_check: bool = False

    @field_validator("lfc_map", mode="after")
    @classmethod
    def _check_lfc_map(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_lfc_map(value)

    @model_validator(mode="after")
    def _validate_signature_source(self) -> ReverseRequest:
        has_cohort = self.cohort_id is not None
        has_lfc = self.lfc_map is not None
        has_lists = (self.up_genes is not None) or (self.down_genes is not None)
        if sum((has_cohort, has_lfc, has_lists)) != 1:
            raise ValueError(
                "Provide exactly one signature source: 'cohort_id', 'lfc_map', "
                "or 'up_genes'/'down_genes'."
            )
        if self.cohort_id is not None:
            _clean_non_blank(self.cohort_id, "cohort_id")
        if has_lists and not (self.up_genes or self.down_genes):
            raise ValueError("At least one of 'up_genes' or 'down_genes' must be non-empty.")
        return self


class TargetRequest(BaseModel):
    """Mode C single- or multi-target modulation request."""

    model_config = _STRICT_REQ_CONFIG

    context_id: ContextId = "tahoe_solid"
    target_genes: list[str] | dict[str, TargetDirection | Literal[1, -1]]
    direction: TargetDirection = "down"
    top_k: int = Field(default=25, ge=1, le=200)
    strict_sign: bool = True
    min_specificity: float | None = None
    max_promiscuity: float | None = Field(default=None, ge=0.0, le=1.0)
    modalities: list[Modality] | None = Field(default_factory=_default_modalities)
    clinical_phases: list[str] | None = None
    exclude_high_toxicity: bool = False

    @field_validator("target_genes", mode="before")
    @classmethod
    def _reject_bool_target_dirs(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            for gene, raw_dir in value.items():
                if isinstance(raw_dir, bool):
                    raise ValueError(
                        f"Invalid boolean direction for target {gene!r}; "
                        "expected 'up', 'down', 1, or -1"
                    )
        return value

    @model_validator(mode="after")
    def _validate_target_genes(self) -> TargetRequest:
        n_targets = len(self.target_genes)
        if n_targets < 1 or n_targets > MAX_TARGET_GENES:
            raise ValueError(
                f"target_genes must contain between 1 and {MAX_TARGET_GENES} entries "
                f"(got {n_targets})"
            )
        if isinstance(self.target_genes, dict):
            for gene, raw_dir in self.target_genes.items():
                _clean_non_blank(gene, "target_genes key")
                if isinstance(raw_dir, bool) or raw_dir not in ("up", "down", 1, -1):
                    raise ValueError(
                        f"Invalid direction {raw_dir!r} for target {gene!r}; "
                        "expected 'up', 'down', 1, or -1"
                    )
        else:
            for gene in self.target_genes:
                _clean_non_blank(gene, "target_genes entry")
        return self


class ExplainRequest(BaseModel):
    """Deep biological explanation request for a query-candidate pair."""

    model_config = _STRICT_REQ_CONFIG

    candidate_id: str
    context_id: ContextId = "tahoe_solid"
    cohort_id: str | None = None
    gene_symbol: str | None = None
    perturbation_id: str | None = None
    up_genes: list[str] | None = Field(default=None, max_length=MAX_GENE_LIST_LEN)
    down_genes: list[str] | None = Field(default=None, max_length=MAX_GENE_LIST_LEN)
    lfc_map: dict[str, float] | None = None
    direction: Direction | None = None
    rank_metric: RankMetric = "stage1_xsum"
    top_n: Literal[100, 150] = 150
    enrichment_provider: Literal["enrichr", "gprofiler", "none"] = "enrichr"
    enrichr_library: str = "MSigDB_Hallmark_2020"
    enrichment_top_n: int = Field(default=10, ge=1, le=50)
    include_literature: bool = False
    literature_page_size: int = Field(default=5, ge=1, le=20)
    max_leading_edge: int = Field(default=50, ge=1, le=200)

    @field_validator("candidate_id", mode="after")
    @classmethod
    def _check_candidate_id(cls, value: str) -> str:
        return _clean_non_blank(value, "candidate_id")

    @field_validator("lfc_map", mode="after")
    @classmethod
    def _check_lfc_map(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        return _validate_lfc_map(value)

    @model_validator(mode="after")
    def _validate_explain_source(self) -> ExplainRequest:
        has_cohort = self.cohort_id is not None
        has_gene = self.gene_symbol is not None
        has_pid = self.perturbation_id is not None
        has_lists = (self.up_genes is not None) or (self.down_genes is not None)
        has_lfc = self.lfc_map is not None
        if sum((has_cohort, has_gene, has_pid, has_lists, has_lfc)) != 1:
            raise ValueError(
                "Provide exactly one query source: 'cohort_id', 'gene_symbol', "
                "'perturbation_id', 'up_genes'/'down_genes', or 'lfc_map'."
            )
        if self.cohort_id is not None:
            _clean_non_blank(self.cohort_id, "cohort_id")
        if self.gene_symbol is not None:
            _clean_non_blank(self.gene_symbol, "gene_symbol")
        if self.perturbation_id is not None:
            _clean_non_blank(self.perturbation_id, "perturbation_id")
        if has_lists and not (self.up_genes or self.down_genes):
            raise ValueError("At least one of 'up_genes' or 'down_genes' must be non-empty.")
        return self


class ExportHtmlRequest(BaseModel):
    """Strict request envelope for in-memory HTML report export (A5b)."""

    model_config = _STRICT_REQ_CONFIG

    payload: ScreeningResponse | SimulationResponse
    title: str = Field(default="PhenoCel Screening Report", min_length=1, max_length=200)
    explanation: ExplainMatchResponse | None = None
    filename: str | None = None

    @field_validator("title", mode="after")
    @classmethod
    def _check_title(cls, value: str) -> str:
        return _clean_non_blank(value, "title")


# ---------------------------------------------------------------------------
# Spatial Data, Chemical Columns & Benchmarks Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatialData:
    """Validated 3D spatial embedding coordinates for a single context."""

    context_id: ContextId
    spatial_source: Literal["precomputed_umap_3d", "runtime_svd_fallback"]
    algorithm: str
    params: dict[str, Any]
    quality_metrics: dict[str, Any]
    x: list[float]
    y: list[float]
    z: list[float]
    moa_group: list[str]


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

# Priority-ordered deterministic macro-class regexes aligned 1:1 with
# scripts/build_spatial_embeddings.py (anti_infective first so bacterial DNA
# gyrase / HIV protease / bacterial antifolate never leak into oncology).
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


def _derive_moa_group(modality: Modality, moa: str | None) -> str:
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


def _compute_svd_3d_fallback(index: ContextIndex) -> SpatialData:
    """Deterministic, fast (<20 ms) randomized SVD-3D fallback on Stage 1 sparse matrix."""
    t0 = time.perf_counter()
    m = index.n_perturbations
    g = index.n_genes
    stage1 = index.stage1_csc

    coords = np.zeros((m, 3), dtype=np.float64)
    if stage1.nnz > 0 and m >= 2 and g >= 1:
        k_proj = min(12, m, g)
        rng = np.random.default_rng(42)
        omega = rng.standard_normal((g, k_proj))
        y_mat = np.asarray(stage1 @ omega, dtype=np.float64)
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
        # B = Q^T A via (A^T Q)^T without densifying A
        b_mat = np.asarray((stage1.T @ q_mat).T, dtype=np.float64)
        u_hat, s_vals, _ = np.linalg.svd(b_mat, full_matrices=False)
        n_dims = min(3, int(u_hat.shape[1]))
        raw_coords = q_mat @ (u_hat[:, :n_dims] * s_vals[:n_dims])
        for dim in range(n_dims):
            col = raw_coords[:, dim]
            pivot = int(np.argmax(np.abs(col)))
            if col[pivot] < 0.0:
                col = -col
            coords[:, dim] = col

    # Center and normalize into [-1, 1] ball (strictly finite)
    coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    coords -= np.mean(coords, axis=0, keepdims=True)
    max_norm = float(np.max(np.linalg.norm(coords, axis=1))) if m > 0 else 0.0
    if math.isfinite(max_norm) and max_norm > 1e-8:
        coords = coords / max_norm

    meta = index.metadata
    moa_groups = [
        _derive_moa_group(meta.modality[i], meta.moa[i]) for i in range(m)
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return SpatialData(
        context_id=index.context_id,
        spatial_source="runtime_svd_fallback",
        algorithm="randomized_svd_3d",
        params={"seed": 42, "n_components": 3, "n_oversamples": 9},
        quality_metrics={"compute_ms": round(elapsed_ms, 2)},
        x=[float(v) for v in coords[:, 0]],
        y=[float(v) for v in coords[:, 1]],
        z=[float(v) for v in coords[:, 2]],
        moa_group=moa_groups,
    )


def _load_or_build_spatial(index: ContextIndex, spatial_dir: Path) -> SpatialData:
    """Load precomputed 3D spatial JSON verifying manifest SHA-256 & exact ID alignment."""
    spatial_file = spatial_dir / f"{index.context_id}_spatial_3d.json"
    if spatial_file.is_file():
        try:
            raw = json.loads(spatial_file.read_text(encoding="utf-8"))
            manifest_sha = sha256_file(index.context_dir / "manifest.json")
            expected_pids = list(index.metadata.perturbation_id)
            if (
                isinstance(raw, dict)
                and isinstance(raw.get("schema_version"), str)
                and bool(raw["schema_version"].strip())
                and raw.get("context_id") == index.context_id
                and raw.get("source_manifest_sha256") == manifest_sha
                and raw.get("n_points") == index.n_perturbations
                and raw.get("perturbation_ids") == expected_pids
            ):
                xs = raw.get("x")
                ys = raw.get("y")
                zs = raw.get("z")
                groups = raw.get("moa_group")
                n = index.n_perturbations
                if (
                    isinstance(xs, list)
                    and isinstance(ys, list)
                    and isinstance(zs, list)
                    and isinstance(groups, list)
                    and len(xs) == n
                    and len(ys) == n
                    and len(zs) == n
                    and len(groups) == n
                ):
                    x_f = [float(v) for v in xs]
                    y_f = [float(v) for v in ys]
                    z_f = [float(v) for v in zs]
                    if (
                        all(math.isfinite(v) for v in x_f)
                        and all(math.isfinite(v) for v in y_f)
                        and all(math.isfinite(v) for v in z_f)
                    ):
                        return SpatialData(
                            context_id=index.context_id,
                            spatial_source="precomputed_umap_3d",
                            algorithm=str(raw.get("algorithm", "umap_3d")),
                            params=dict(raw.get("params") or {}),
                            quality_metrics=dict(raw.get("quality_metrics") or {}),
                            x=x_f,
                            y=y_f,
                            z=z_f,
                            moa_group=[str(g) for g in groups],
                        )
        except Exception as exc:
            logger.warning(
                "Failed to validate precomputed spatial artifact %s (%s); using SVD-3D fallback.",
                spatial_file,
                exc,
            )

    return _compute_svd_3d_fallback(index)


def _read_chem_columns(
    index: ContextIndex,
) -> tuple[list[str | None], list[str | None]]:
    """Read optional ``smiles_canonical`` and ``inchikey`` from metadata.parquet once."""
    n_rows = index.n_perturbations
    smiles: list[str | None] = [None] * n_rows
    inchikey: list[str | None] = [None] * n_rows
    meta_path = index.context_dir / "metadata.parquet"
    if not meta_path.is_file():
        return smiles, inchikey
    try:
        pf = pq.ParquetFile(meta_path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in ("smiles_canonical", "inchikey") if c in avail]
        if cols:
            table = pq.read_table(meta_path, columns=cols, use_threads=False)
            if int(table.num_rows) == n_rows:
                if "smiles_canonical" in avail:
                    smiles = [
                        (str(v).strip() or None) if v is not None else None
                        for v in table["smiles_canonical"].to_pylist()
                    ]
                if "inchikey" in avail:
                    inchikey = [
                        (str(v).strip() or None) if v is not None else None
                        for v in table["inchikey"].to_pylist()
                    ]
            del table
            pa.default_memory_pool().release_unused()
    except Exception as exc:
        logger.warning("Could not read chemical columns from %s: %s", meta_path, exc)
    return smiles, inchikey


def _extract_gene_symbols(raw_entries: Sequence[Any]) -> list[str]:
    """Extract ordered HGNC symbols from either ``[[gene, score], ...]`` or ``[gene, ...]``."""
    out: list[str] = []
    for entry in raw_entries:
        if isinstance(entry, (list, tuple)) and entry:
            sym = str(entry[0]).strip().upper()
        else:
            sym = str(entry).strip().upper()
        if sym:
            out.append(sym)
    return out


def _sanitize_finite(obj: Any) -> Any:
    """Recursively ensure all floats are finite (replaces any unexpected NaN/Inf with None)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_finite(v) for v in obj]
    return obj


def _extract_benchmarks_summary(
    benchmarks_path: Path,
    cohorts_path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Extract auditable 1:1 compact benchmarks summary and cohort lookup map."""
    cohorts_by_id: dict[str, dict[str, Any]] = {}
    cohorts_presets: list[dict[str, Any]] = []
    attribution_and_licenses: dict[str, Any] = {}

    if cohorts_path.is_file():
        raw_cohorts = json.loads(cohorts_path.read_text(encoding="utf-8"))
        attribution_and_licenses = dict(raw_cohorts.get("attribution_and_licenses") or {})
        for coh in raw_cohorts.get("cohorts") or []:
            cid = str(coh["cohort_id"]).strip().lower()
            up_syms = _extract_gene_symbols(coh.get("up_genes") or [])
            down_syms = _extract_gene_symbols(coh.get("down_genes") or [])
            gt_app = coh.get("ground_truth_approved") or []
            gt_p3 = coh.get("ground_truth_phase3_plus") or []
            meta_card: dict[str, Any] = {
                "cohort_id": cid,
                "disease_name": coh.get("disease_name"),
                "context_id": coh.get("context_id"),
                "lineage_group": coh.get("lineage_group"),
                "creeds_id": coh.get("creeds_id"),
                "geo_id": coh.get("geo_id"),
                "mondo_id": coh.get("mondo_id"),
                "do_id": coh.get("do_id"),
                "cell_type": coh.get("cell_type"),
                "n_ctrl": coh.get("n_ctrl"),
                "n_pert": coh.get("n_pert"),
                "n_up": len(up_syms),
                "n_down": len(down_syms),
                "n_approved_gt": len(gt_app),
                "n_phase3_plus_gt": len(gt_p3),
            }
            cohorts_presets.append(meta_card)
            cohorts_by_id[cid] = {
                "meta": meta_card,
                "up_genes": up_syms,
                "down_genes": down_syms,
            }

    if not benchmarks_path.is_file():
        return (
            {
                "available": False,
                "cohorts_presets": cohorts_presets,
                "attribution_and_licenses": attribution_and_licenses,
                "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
            },
            cohorts_by_id,
        )

    raw = json.loads(benchmarks_path.read_text(encoding="utf-8"))

    # --- Provenance & limitations ---
    raw_prov = raw.get("provenance") or {}
    provenance_summary = {
        "schema_version": raw.get("schema_version"),
        "index_version": raw.get("index_version"),
        "generated_at_utc": raw.get("generated_at_utc"),
        "model_id": raw_prov.get("model_id"),
        "model_revision": raw_prov.get("model_revision"),
        "serving_engine": raw_prov.get("serving_engine"),
        "quantization_index": raw_prov.get("quantization_index"),
        "concentration_um": raw_prov.get("concentration_um"),
        "n_repeats_index": raw_prov.get("n_repeats_index"),
        "research_use_only_notice": raw_prov.get(
            "research_use_only_notice", RESEARCH_USE_ONLY_NOTICE
        ),
    }

    # --- Benchmark 1: MoA self-retrieval + a-priori stratification ---
    b1_raw = raw.get("benchmark1_moa_self_retrieval") or {}
    b1_metrics_keep = (
        "stage1_xsum_n150_tau",
        "stage1_xsum_n150_raw",
        "stage1_xcos_n150_tau",
        "stage2_xsum_n150_raw",
        "stage2_xsum_n150_tau",
        "naive_full_cosine_raw_lfc",
        "naive_full_cosine_zscore",
    )
    b1_eval_keys = ("exact_moa_ge2", "atomic_moa_list_ge2")
    b1_scalar_fields = (
        "macro_auroc",
        "macro_mrr",
        "macro_recall_at_10",
        "macro_hit_at_10",
        "query_mean_auroc",
        "query_mean_mrr",
        "query_mean_recall_at_10",
        "n_queries",
        "n_classes",
        "n_pool",
    )

    def _compact_b1_eval(eval_obj: Any) -> dict[str, Any] | None:
        if not isinstance(eval_obj, Mapping):
            return None
        return {k: eval_obj[k] for k in b1_scalar_fields if k in eval_obj}

    b1_contexts: dict[str, Any] = {}
    for ctx in ("tahoe_solid", "k562_aligned"):
        ctx_raw = (b1_raw.get("contexts") or {}).get(ctx) or {}
        core_raw = (ctx_raw.get("cohorts") or {}).get("core_clinical") or {}
        strata_out: dict[str, Any] = {}
        for stratum in ("non_toxic_z_le_2", "all"):
            st_raw = core_raw.get(stratum) or {}
            metrics_raw = st_raw.get("metrics") or {}
            strata_out[stratum] = {
                "pool_summary": st_raw.get("pool_summary"),
                "metrics": {
                    m_key: {
                        e_key: _compact_b1_eval((metrics_raw.get(m_key) or {}).get(e_key))
                        for e_key in b1_eval_keys
                        if e_key in (metrics_raw.get(m_key) or {})
                    }
                    for m_key in b1_metrics_keep
                    if m_key in metrics_raw
                },
            }
        b1_contexts[ctx] = {
            "n_drugs_evaluated": ctx_raw.get("n_drugs_evaluated"),
            "n_genes": ctx_raw.get("n_genes"),
            "role": ctx_raw.get("role"),
            "core_clinical": strata_out,
        }

    ap_raw = b1_raw.get("apriori_biological_stratification") or {}
    ap_axes_keep = (
        "target_expression_strata",
        "therapeutic_domain_strata",
        "transcriptional_activity_stage2_l2_norm",
    )
    ap_contexts: dict[str, Any] = {}
    for ctx in ("tahoe_solid", "k562_aligned"):
        ctx_axes = (
            ((ap_raw.get("contexts") or {}).get(ctx) or {})
            .get("core_clinical", {})
            .get("all", {})
            .get("axes", {})
        )
        axes_out: dict[str, Any] = {}
        for axis_key in ap_axes_keep:
            axis_obj = ctx_axes.get(axis_key) or {}
            axis_summary: dict[str, Any] = {}
            for stratum_name, stratum_val in axis_obj.items():
                pool = stratum_val.get("query_stratum_over_full_cohort_pool") or {}
                axis_summary[stratum_name] = {
                    "n_stratum_drugs": stratum_val.get("n_stratum_drugs"),
                    "stage1_xsum_n150_tau": {
                        ek: _compact_b1_eval((pool.get("stage1_xsum_n150_tau") or {}).get(ek))
                        for ek in b1_eval_keys
                    },
                    "naive_full_cosine_raw_lfc": {
                        ek: _compact_b1_eval(
                            (pool.get("naive_full_cosine_raw_lfc") or {}).get(ek)
                        )
                        for ek in b1_eval_keys
                    },
                }
            axes_out[axis_key] = axis_summary
        ap_contexts[ctx] = axes_out

    benchmark1_out = {
        "contexts": b1_contexts,
        "apriori_biological_stratification": {
            "target_expression_threshold": ap_raw.get("target_expression_threshold"),
            "contexts": ap_contexts,
        },
    }

    # --- Benchmark 2: Positive controls + Lineage ablation + SigCom LINCS ---
    b2_raw = raw.get("benchmark2_positive_controls") or {}
    pc_raw = b2_raw.get("k562_aligned_positive_controls") or {}
    pc_s1_tau = (pc_raw.get("metrics_tau") or {}).get("stage1_xsum_n150") or {}
    psmb5_raw = pc_raw.get("psmb5_cytotoxicity_guardrail_audit") or {}

    lin_raw = b2_raw.get("lineage_misalignment_ablation") or {}
    lin_paired = lin_raw.get("paired_comparisons_aligned_vs_misaligned") or {}

    def _compact_lineage_pair(metric_key: str) -> dict[str, Any]:
        entry = (lin_paired.get(metric_key) or {}).get("axes_11") or {}
        aligned_s = entry.get("aligned_summary") or {}
        misaligned_s = entry.get("misaligned_summary") or {}
        mrr_a = aligned_s.get("mrr_best_inhibitor")
        mrr_m = misaligned_s.get("mrr_best_inhibitor")
        mrr_ratio = (
            float(mrr_a) / float(mrr_m)
            if isinstance(mrr_a, (int, float))
            and isinstance(mrr_m, (int, float))
            and float(mrr_m) > 0.0
            else None
        )
        return {
            "aligned_summary": aligned_s,
            "misaligned_summary": misaligned_s,
            "mrr_best_ratio_aligned_over_misaligned": mrr_ratio,
            "wilcoxon_best_rank": entry.get("wilcoxon_best_rank"),
            "wilcoxon_mean_rank": entry.get("wilcoxon_mean_rank"),
        }

    lincs_raw = b2_raw.get("external_comparison_sigcom_lincs") or {}
    lincs_cov = lincs_raw.get("coverage_ledger") or {}
    lincs_shared_ledger = {
        k: v
        for k, v in (lincs_cov.get("shared_drug_universe") or {}).items()
        if k not in ("excluded_collisions_sample", "inhibitor_mapping_audit")
    }
    lincs_sdu = lincs_raw.get("shared_drug_universe_evaluation") or {}
    lincs_h2h = lincs_raw.get("head_to_head_shared_universe_summary") or {}

    benchmark2_out = {
        "k562_aligned_positive_controls": {
            "n_drugs_pool": pc_raw.get("n_drugs_pool"),
            "n_queries": pc_raw.get("n_queries"),
            "n_unique_inhibitors": pc_raw.get("n_unique_inhibitors"),
            "stage1_xsum_n150_tau": {
                "summary_11_axes": pc_s1_tau.get("summary_11_axes"),
                "axes_11": pc_s1_tau.get("axes_11"),
                "table_rows_13": pc_s1_tau.get("table_rows_13"),
            },
            "psmb5_cytotoxicity_guardrail_audit": {
                "psmb5_crispr": psmb5_raw.get("psmb5_crispr"),
                "inhibitors": psmb5_raw.get("inhibitors"),
                "stage1_xsum_n150": (
                    psmb5_raw.get("ranking_comparison_by_metric") or {}
                ).get("stage1_xsum_n150"),
            },
        },
        "lineage_misalignment_ablation": {
            "n_shared_genes": lin_raw.get("n_shared_genes"),
            "stage1_xsum_n150_tau": _compact_lineage_pair("stage1_xsum_n150_tau"),
            "stage2_xsum_n150_tau": _compact_lineage_pair("stage2_xsum_n150_tau"),
        },
        "external_comparison_sigcom_lincs": {
            "coverage_ledger": {
                "phenocel_k562_aligned": lincs_cov.get("phenocel_k562_aligned"),
                "sigcom_lincs_l1000_consensus_2021": lincs_cov.get(
                    "sigcom_lincs_l1000_consensus_2021"
                ),
                "shared_drug_universe": lincs_shared_ledger,
            },
            "operational_latency_comparison": lincs_raw.get(
                "operational_latency_comparison"
            ),
            "shared_drug_universe_summary": {
                "phenocel_stage1_xsum_n150_tau_common13": (
                    lincs_sdu.get("phenocel_stage1_xsum_n150_tau_common13") or {}
                ).get("summary_axes"),
                "phenocel_stage1_xsum_n150_tau_all14": (
                    lincs_sdu.get("phenocel_stage1_xsum_n150_tau_all14") or {}
                ).get("summary_axes"),
                "sigcom_lincs_top150_extreme": (
                    lincs_sdu.get("sigcom_lincs_top150_extreme") or {}
                ).get("summary_axes"),
                "sigcom_lincs_top250_extreme": (
                    lincs_sdu.get("sigcom_lincs_top250_extreme") or {}
                ).get("summary_axes"),
            },
            "head_to_head": {
                "axis_level_wins_vs_top150": lincs_h2h.get("axis_level_wins_vs_top150"),
                "axis_level_wins_vs_top250": lincs_h2h.get("axis_level_wins_vs_top250"),
                "gene_level_wins_vs_top150": lincs_h2h.get("gene_level_wins_vs_top150"),
                "wilcoxon_phenocel_vs_lincs_top150_axes": lincs_h2h.get(
                    "wilcoxon_phenocel_vs_lincs_top150_axes"
                ),
                "per_axis_11": lincs_h2h.get("per_axis_11"),
            },
        },
    }

    # --- Benchmark 4: Mode B disease reversal ---
    b4_raw = raw.get("benchmark4_mode_b_disease_reversal") or {}
    b4_methods_keep = (
        "phenocel_stage1_xsum_n150_unfiltered",
        "phenocel_stage1_xsum_n150_no_high_tox",
        "phenocel_stage1_xsum_n150_non_toxic_z_le_2",
        "phenocel_stage2_lfc_xsum_n150_unfiltered",
        "naive_full_cosine_raw_lfc_reversed",
        "sigcom_lincs_full_signature",
        "sigcom_lincs_top150",
    )

    def _filter_mode_b_block(block: Mapping[str, Any] | None) -> dict[str, Any]:
        if not isinstance(block, Mapping):
            return {}
        out: dict[str, Any] = {}
        for tier in ("approved", "phase3_plus"):
            tier_obj = block.get(tier)
            if isinstance(tier_obj, Mapping):
                out[tier] = {
                    mk: tier_obj[mk] for mk in b4_methods_keep if mk in tier_obj
                }
        return out

    b4_macros_raw = b4_raw.get("macro_summaries") or {}
    b4_macros_out: dict[str, Any] = {}
    for group_key in ("all_7_cohorts", "myeloid_leukemias_2", "solid_tumors_5"):
        g_obj = b4_macros_raw.get(group_key) or {}
        b4_macros_out[group_key] = {
            "cohorts": g_obj.get("cohorts"),
            "shared_drug_universe": _filter_mode_b_block(
                g_obj.get("shared_drug_universe")
            ),
            "native_catalog": _filter_mode_b_block(g_obj.get("native_catalog")),
            "top25_cytotoxicity_audit": g_obj.get("top25_cytotoxicity_audit"),
        }

    def _compact_tox_audit(audit_obj: Any) -> dict[str, Any]:
        if not isinstance(audit_obj, Mapping):
            return {}
        return {
            str(method_k): {
                str(fk): fv
                for fk, fv in method_v.items()
                if not isinstance(fv, (list, dict))
            }
            for method_k, method_v in audit_obj.items()
            if isinstance(method_v, Mapping)
        }

    b4_per_cohort_out: dict[str, Any] = {}
    for cid, c_obj in (b4_raw.get("per_cohort") or {}).items():
        qdiag = c_obj.get("query_diagnostics") or {}
        b4_per_cohort_out[cid] = {
            "cohort_id": c_obj.get("cohort_id"),
            "disease_name": c_obj.get("disease_name"),
            "context_id": c_obj.get("context_id"),
            "lineage_group": c_obj.get("lineage_group"),
            "creeds_id": c_obj.get("creeds_id"),
            "geo_id": c_obj.get("geo_id"),
            "mondo_id": c_obj.get("mondo_id"),
            "n_ctrl": c_obj.get("n_ctrl"),
            "n_pert": c_obj.get("n_pert"),
            "coverage_ratio": qdiag.get("coverage_ratio"),
            "ground_truth_counts": c_obj.get("ground_truth_counts"),
            "shared_drug_universe": _filter_mode_b_block(
                c_obj.get("shared_drug_universe")
            ),
            "native_catalog": _filter_mode_b_block(c_obj.get("native_catalog")),
            "top25_cytotoxicity_audit": _compact_tox_audit(
                c_obj.get("top25_cytotoxicity_audit")
            ),
        }

    benchmark4_out = {
        "fairness_contract": b4_raw.get("fairness_contract"),
        "macro_summaries": b4_macros_out,
        "per_cohort": b4_per_cohort_out,
        "cytotoxicity_audit_disclosure": (
            "Szalai viability_stress_score fractions are evaluated on PhenoCel's shared "
            "0.5 uM stress scale; external Broad Hub cytotoxic MoA fractions "
            "(frac_cytotoxic_moa) are reported alongside to cross-check mechanism-level "
            "cytotoxicity independently of the Szalai panel."
        ),
    }

    # --- Benchmark 3 / Gate 5: Quantization (strictly zero global absolute Pearson) ---
    b3_raw = raw.get("benchmark3_quantization") or {}
    b3_cfgs_raw = b3_raw.get("configs_vs_bf16_ref") or {}
    b3_cfgs_out: dict[str, Any] = {}
    for cfg_name in ("bf16_ceiling", "int8", "nf4"):
        cfg_obj = b3_cfgs_raw.get(cfg_name) or {}
        pds = cfg_obj.get("primary_pds_residual_delta") or {}
        s1 = cfg_obj.get("stage1_ordinal") or {}
        dd = cfg_obj.get("delta_and_des") or {}
        ds = cfg_obj.get("downstream_dual_space_scorer") or {}
        gq = cfg_obj.get("generation_quality") or {}
        b3_cfgs_out[cfg_name] = {
            "primary_pds_residual_delta": {
                "weighted_mean_pds_l1": pds.get("weighted_mean_pds_l1"),
                "weighted_mean_pds_cosine": pds.get("weighted_mean_pds_cosine"),
                "weighted_top1_accuracy_l1": pds.get("weighted_top1_accuracy_l1"),
                "weighted_top1_accuracy_cosine": pds.get(
                    "weighted_top1_accuracy_cosine"
                ),
                "per_stratum": pds.get("per_stratum"),
            },
            "stage1_ordinal": {
                "top50_rbo_09_norm_mean": s1.get("top50_rbo_09_norm_mean"),
                "top50_signed_jaccard_mean": s1.get("top50_signed_jaccard_mean"),
                "top150_signed_jaccard_mean": s1.get("top150_signed_jaccard_mean"),
                "w_bar_pearson_mean": s1.get("w_bar_pearson_mean"),
                "w_bar_spearman_mean": s1.get("w_bar_spearman_mean"),
                "per_stratum": s1.get("per_stratum"),
            },
            "delta_and_des": {
                "des_residual_delta_directional_recovery_mean": dd.get(
                    "des_residual_delta_directional_recovery_mean"
                ),
                "des_predicted_lfc_directional_recovery_mean": dd.get(
                    "des_predicted_lfc_directional_recovery_mean"
                ),
                "des_top150_directional_recovery_mean": dd.get(
                    "des_top150_directional_recovery_mean"
                ),
                "residual_delta_spearman_emitted_degs_mean": dd.get(
                    "residual_delta_spearman_emitted_degs_mean"
                ),
                "residual_delta_pearson_emitted_degs_mean": dd.get(
                    "residual_delta_pearson_emitted_degs_mean"
                ),
                "residual_delta_spearman_top150_mean": dd.get(
                    "residual_delta_spearman_top150_mean"
                ),
                "residual_delta_pearson_top150_mean": dd.get(
                    "residual_delta_pearson_top150_mean"
                ),
            },
            "downstream_dual_space_scorer": ds,
            "generation_quality": gq,
        }

    smoke_raw = b3_raw.get("smoke_hardware_and_audit_summary") or {}
    hw_out: dict[str, Any] = {}
    for hw_cfg, hw_obj in (smoke_raw.get("configs") or {}).items():
        tp = hw_obj.get("throughput_probe") or {}
        hw_out[hw_cfg] = {
            "gpu_name": hw_obj.get("gpu_name"),
            "audit_passed": hw_obj.get("audit_passed"),
            "audit_counts": hw_obj.get("audit_counts"),
            "vram_model_allocated_gb": hw_obj.get("vram_model_allocated_gb"),
            "vram_peak_allocated_gb": hw_obj.get("vram_peak_allocated_gb"),
            "decode_tokens_per_sec": tp.get("decode_tokens_per_sec"),
            "batch_size": tp.get("batch_size"),
        }

    b3_prov = b3_raw.get("provenance") or {}
    benchmark3_out = {
        "provenance": {
            "model_id": b3_prov.get("model_id"),
            "model_revision": b3_prov.get("model_revision"),
            "n_perturbations": b3_prov.get("n_perturbations"),
            "n_repeats": b3_prov.get("n_repeats"),
            "max_new_tokens": b3_prov.get("max_new_tokens"),
            "bnb_skip_modules": b3_prov.get("bnb_skip_modules"),
            "stratum_counts": b3_prov.get("stratum_counts"),
            "metric_contract_note": b3_prov.get("metric_contract_note"),
        },
        "configs": b3_cfgs_out,
        "hardware": hw_out,
        "greedy_128tok_probe": smoke_raw.get("greedy_comparison_vs_bf16"),
        "gate5_decision": b3_raw.get("gate5_decision"),
    }

    summary = _sanitize_finite(
        {
            "available": True,
            "provenance": provenance_summary,
            "limitations": raw.get("limitations") or [],
            "benchmark1": benchmark1_out,
            "benchmark2": benchmark2_out,
            "benchmark4_mode_b": benchmark4_out,
            "benchmark3_gate5": benchmark3_out,
            "cohorts_presets": cohorts_presets,
            "attribution_and_licenses": attribution_and_licenses,
        }
    )
    return cast(dict[str, Any], summary), cohorts_by_id


# ---------------------------------------------------------------------------
# App State & Startup Resolution
# ---------------------------------------------------------------------------


def _resolve_default_registry(*, offline: bool | None) -> IndexRegistry:
    """Resolve local index root with repo ``.cache/indices`` fallback for local dev."""
    env_root = os.environ.get(ENV_INDEX_ROOT, "").strip()
    if env_root:
        return IndexRegistry(offline=offline)
    repo_indices = REPO_ROOT / ".cache" / "indices"
    if (repo_indices / "v0.1").is_dir():
        return IndexRegistry(root=repo_indices, offline=offline)
    return IndexRegistry(offline=offline)


@dataclass
class AtlasState:
    """Shared read-only runtime state for the Spatial Atlas FastAPI app."""

    service: PhenoCelService
    spatial_dir: Path
    benchmarks_path: Path
    cohorts_path: Path
    initialized: bool = False
    contexts_ready: list[ContextId] = field(default_factory=list)
    spatial: dict[ContextId, SpatialData] = field(default_factory=dict)
    chem_cols: dict[ContextId, tuple[list[str | None], list[str | None]]] = field(
        default_factory=dict
    )
    catalog_cache: dict[ContextId, dict[str, Any]] = field(default_factory=dict)
    benchmarks_summary: dict[str, Any] = field(default_factory=dict)
    cohorts_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)

    def ensure_initialized(self) -> None:
        if self.initialized:
            return
        self.contexts_ready = []
        self.spatial.clear()
        self.chem_cols.clear()
        self.catalog_cache.clear()

        for ctx_id in VALID_CONTEXT_IDS:
            if not self.service.registry.is_local_complete(ctx_id):
                if self.service.registry.repo_id and not self.service.offline:
                    try:
                        self.service.registry.ensure_local(ctx_id)
                    except (IndexNotAvailableError, IndexIntegrityError, Exception) as exc:
                        logger.warning(
                            "Could not download context %s from %s: %s",
                            ctx_id,
                            self.service.registry.repo_id,
                            exc,
                        )
                        continue
                else:
                    continue

            try:
                index = self.service.get_context_index(ctx_id)
                self.spatial[ctx_id] = _load_or_build_spatial(index, self.spatial_dir)
                self.chem_cols[ctx_id] = _read_chem_columns(index)
                self.contexts_ready.append(ctx_id)
            except (IndexNotAvailableError, IndexIntegrityError) as exc:
                logger.warning("Context %s unavailable at startup: %s", ctx_id, exc)
            except Exception as exc:
                logger.warning("Unexpected error loading context %s: %s", ctx_id, exc)

        self.benchmarks_summary, self.cohorts_by_id = _extract_benchmarks_summary(
            self.benchmarks_path, self.cohorts_path
        )
        self.initialized = True

    def get_ready_context(self, context_id: ContextId) -> tuple[ContextIndex, SpatialData]:
        self.ensure_initialized()
        if context_id not in self.spatial:
            # Attempt lazy load if local files appeared after startup
            if self.service.registry.is_local_complete(context_id):
                index = self.service.get_context_index(context_id)
                self.spatial[context_id] = _load_or_build_spatial(index, self.spatial_dir)
                self.chem_cols[context_id] = _read_chem_columns(index)
                if context_id not in self.contexts_ready:
                    self.contexts_ready.append(context_id)
            else:
                raise IndexNotAvailableError(
                    f"Context {context_id!r} index is not available locally. "
                    "Set PHENOCEL_INDEX_ROOT to a local v0.1 index directory or configure "
                    "PHENOCEL_INDEX_REPO_ID."
                )
        return self.service.get_context_index(context_id), self.spatial[context_id]


# ---------------------------------------------------------------------------
# Mode B A1 Disease Pole & Mode C A2 Decision Cube Builders
# ---------------------------------------------------------------------------


def _compute_disease_pole(
    *,
    service: PhenoCelService,
    index: ContextIndex,
    spatial: SpatialData,
    screening: ScreeningResponse,
    up_genes: list[str] | None,
    down_genes: list[str] | None,
    lfc_map: dict[str, float] | None,
    context_id: ContextId,
    rank_metric: RankMetric,
    top_n: Literal[100, 150],
    modalities: list[Modality] | None,
) -> dict[str, Any]:
    """Compute approximate 3D disease pole (A1) using public PhenoCelService APIs only."""
    mimic_resp = service.reverse_disease_signature(
        up_genes=up_genes,
        down_genes=down_genes,
        lfc_map=lfc_map,
        context_id=context_id,
        direction="mimic",
        top_k=15,
        rank_metric=rank_metric,
        top_n=top_n,
        strict_sign=True,
        modalities=modalities,
        max_matched_genes=0,
    )
    strong_mimics = [
        r for r in mimic_resp.results if r.tau_score >= DISEASE_POLE_MIMIC_TAU_THRESHOLD
    ]

    vec = np.zeros(3, dtype=np.float64)
    anchor_ids: list[str] = []
    if len(strong_mimics) >= DISEASE_POLE_MIN_MIMICS:
        method = "connectivity_weighted_mimic_barycenter"
        for res in strong_mimics:
            row = index.row_of(res.perturbation_id)
            weight = float(res.tau_score)
            vec[0] += weight * spatial.x[row]
            vec[1] += weight * spatial.y[row]
            vec[2] += weight * spatial.z[row]
            anchor_ids.append(res.perturbation_id)
    else:
        method = "antipodal_reverser_pole"
        rev_candidates = [
            r for r in screening.results[:15] if r.tau_score < 0.0
        ]
        if not rev_candidates:
            rev_resp = service.reverse_disease_signature(
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                context_id=context_id,
                direction="reverse",
                top_k=15,
                rank_metric=rank_metric,
                top_n=top_n,
                strict_sign=True,
                modalities=modalities,
                max_matched_genes=0,
            )
            rev_candidates = [r for r in rev_resp.results[:15] if r.tau_score < 0.0]

        for res in rev_candidates:
            row = index.row_of(res.perturbation_id)
            weight = abs(float(res.tau_score))
            vec[0] -= weight * spatial.x[row]
            vec[1] -= weight * spatial.y[row]
            vec[2] -= weight * spatial.z[row]
            anchor_ids.append(res.perturbation_id)

    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-8:
        coords = [0.0, 0.0, DISEASE_POLE_RADIUS]
    else:
        scaled = (vec / norm) * DISEASE_POLE_RADIUS
        coords = [float(scaled[0]), float(scaled[1]), float(scaled[2])]

    return {
        "coords": coords,
        "radius": DISEASE_POLE_RADIUS,
        "method": method,
        "n_anchors": len(anchor_ids),
        "anchor_ids": anchor_ids,
        "disclosure": DISEASE_POLE_DISCLOSURE,
    }


def _linear_norm(values: NDArray[np.float64], lo: float, hi: float) -> NDArray[np.float64]:
    span = hi - lo
    if not math.isfinite(span) or span < 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return np.clip(2.0 * (values - lo) / span - 1.0, -1.0, 1.0)


def _build_decision_cube(
    *,
    index: ContextIndex,
    req: TargetRequest,
    screening: ScreeningResponse,
) -> dict[str, Any]:
    """Build Mode C 3D Decision Cube coordinates enforcing A2 decoder purity and X=0 visibility."""
    m = index.n_perturbations
    meta = index.metadata

    # Parse requested targets into (symbol, desired_sign)
    parsed_targets: list[tuple[str, int]] = []
    if isinstance(req.target_genes, dict):
        for raw_gene, raw_dir in req.target_genes.items():
            sym = raw_gene.strip().upper()
            sign = 1 if raw_dir in ("up", 1) else -1
            parsed_targets.append((sym, sign))
    else:
        sign = 1 if req.direction == "up" else -1
        for raw_gene in req.target_genes:
            parsed_targets.append((raw_gene.strip().upper(), sign))

    # Deduplicate preserving order while resolving columns
    found_syms: list[str] = []
    found_cols: list[int] = []
    found_signs: list[int] = []
    seen_syms: set[str] = set()
    for sym, sign in parsed_targets:
        if sym in seen_syms:
            continue
        seen_syms.add(sym)
        col = index.gene_to_col.get(sym)
        if col is not None:
            found_syms.append(sym)
            found_cols.append(col)
            found_signs.append(sign)

    # A2 decoder purity: eligible rows from active modalities AND single decoder
    if req.modalities is not None:
        mod_set = set(req.modalities)
        mod_mask = np.fromiter(
            (mod in mod_set for mod in meta.modality), dtype=np.bool_, count=m
        )
    else:
        mod_mask = np.ones(m, dtype=np.bool_)

    active_decoder: str | None = None
    elig_candidates = np.flatnonzero(mod_mask)
    if elig_candidates.size > 0:
        decs_present = {meta.decoder_used[int(r)] for r in elig_candidates}
        if len(decs_present) == 1:
            active_decoder = next(iter(decs_present))
            eligible_mask = mod_mask
        else:
            # Never mix raw Stage 2 LFCs across decoders (prefer 'tahoe' when present)
            active_decoder = (
                "tahoe" if "tahoe" in decs_present else meta.decoder_used[int(elig_candidates[0])]
            )
            eligible_mask = mod_mask & np.fromiter(
                (dec == active_decoder for dec in meta.decoder_used), dtype=np.bool_, count=m
            )
    else:
        eligible_mask = mod_mask

    elig_idx = np.flatnonzero(eligible_mask)
    is_eligible_list = [bool(v) for v in eligible_mask.tolist()]
    z_all = np.asarray(meta.viability_stress_score, dtype=np.float64)

    soft_clamp_blocked = any(
        (s.desired_direction == "down" and s.n_negative_lfc_rows == 0)
        or (s.desired_direction == "up" and s.n_positive_lfc_rows == 0)
        for s in screening.target_basal_summaries
    )

    if elig_idx.size > 0:
        z_lo = min(-1.0, float(np.min(z_all[elig_idx])))
        z_hi = max(STRESS_HIGH_Z + 1.0, float(np.max(z_all[elig_idx])))
    else:
        z_lo, z_hi = -1.0, STRESS_HIGH_Z + 1.0

    z_norm_arr = np.zeros(m, dtype=np.float64)
    if elig_idx.size > 0:
        z_norm_arr[elig_idx] = _linear_norm(z_all[elig_idx], z_lo, z_hi)
    z_alert_norm = float(2.0 * (STRESS_ALERT_Z - z_lo) / (z_hi - z_lo) - 1.0)
    z_high_norm = float(2.0 * (STRESS_HIGH_Z - z_lo) / (z_hi - z_lo) - 1.0)

    # A2 all-targets-missing edge case (0 NaN/Inf)
    if not found_cols or elig_idx.size == 0:
        zeros = [0.0] * m
        return {
            "target_lfc": zeros,
            "target_specificity": zeros,
            "viability_stress_score": [float(v) for v in z_all],
            "x_norm": zeros,
            "y_norm": zeros,
            "z_norm": [float(v) for v in z_norm_arr],
            "is_eligible_modality": is_eligible_list,
            "active_decoder": active_decoder,
            "x_zero_norm": 0.0,
            "z_alert_norm": z_alert_norm,
            "z_high_norm": z_high_norm,
            "x_axis_label": "Target Stage 2 LFC (target missing)",
            "axis_ranges": {
                "x": [0.0, 0.0],
                "y": [0.0, 0.0],
                "z": [z_lo, z_hi],
            },
            "soft_clamp_blocked": False,
            "all_targets_missing": len(found_cols) == 0,
        }

    # Compute raw LFC and delegate specificity to phenocel.scoring.guardrails.target_specificity
    lfc_elig = np.asarray(index.stage2_lfc[np.ix_(elig_idx, found_cols)], dtype=np.float64)
    signs_arr = np.asarray(found_signs, dtype=np.float64)
    spec_elig = target_specificity(
        lfc_elig,
        signs_arr,
        meta.stage2_l2_norm[elig_idx],
        index.n_genes,
    )

    same_direction = len(set(found_signs)) == 1
    if same_direction:
        x_elig = np.mean(lfc_elig, axis=1)
        x_axis_label = (
            f"{found_syms[0]} Stage 2 LFC"
            if len(found_syms) == 1
            else "Mean Target Stage 2 LFC"
        )
    else:
        x_elig = (lfc_elig @ signs_arr) / float(len(found_cols))
        x_axis_label = "Mean Desired-Direction Target Stage 2 LFC"

    raw_x_min = float(np.min(x_elig))
    raw_x_max = float(np.max(x_elig))
    x_lo = min(0.0, raw_x_min)
    x_hi = max(0.0, raw_x_max)
    x_span = x_hi - x_lo
    if x_span < 1e-8:
        x_lo, x_hi = -0.5, 0.5
    else:
        # Preserve a visible margin past X = 0 when all points lie strictly on one side
        if raw_x_min >= 0.0:
            x_lo = -0.10 * x_span
        if raw_x_max <= 0.0:
            x_hi = 0.10 * x_span
    x_zero_norm = float(2.0 * (0.0 - x_lo) / (x_hi - x_lo) - 1.0)

    y_lo = float(np.min(spec_elig))
    y_hi = float(np.max(spec_elig))
    if y_hi - y_lo < 1e-8:
        y_lo, y_hi = y_lo - 0.5, y_hi + 0.5

    target_lfc_arr = np.zeros(m, dtype=np.float64)
    target_spec_arr = np.zeros(m, dtype=np.float64)
    x_norm_arr = np.zeros(m, dtype=np.float64)
    y_norm_arr = np.zeros(m, dtype=np.float64)

    target_lfc_arr[elig_idx] = x_elig
    target_spec_arr[elig_idx] = spec_elig
    x_norm_arr[elig_idx] = _linear_norm(x_elig, x_lo, x_hi)
    y_norm_arr[elig_idx] = _linear_norm(spec_elig, y_lo, y_hi)

    return {
        "target_lfc": [float(v) for v in target_lfc_arr],
        "target_specificity": [float(v) for v in target_spec_arr],
        "viability_stress_score": [float(v) for v in z_all],
        "x_norm": [float(v) for v in x_norm_arr],
        "y_norm": [float(v) for v in y_norm_arr],
        "z_norm": [float(v) for v in z_norm_arr],
        "is_eligible_modality": is_eligible_list,
        "active_decoder": active_decoder,
        "x_zero_norm": x_zero_norm,
        "z_alert_norm": z_alert_norm,
        "z_high_norm": z_high_norm,
        "x_axis_label": x_axis_label,
        "axis_ranges": {
            "x": [x_lo, x_hi],
            "y": [y_lo, y_hi],
            "z": [z_lo, z_hi],
        },
        "soft_clamp_blocked": soft_clamp_blocked,
        "all_targets_missing": False,
    }


def _build_gene_constellation(
    index: ContextIndex,
    explanation: ExplainMatchResponse,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Build Top-50 unique gene nodes with exact Stage 1 weight and Stage 2 LFC."""
    cand_row = index.row_of(explanation.candidate.perturbation_id)
    cols, vals = index.stage1_row(cand_row)
    s1_map: dict[int, float] = {
        int(c): float(v) for c, v in zip(cols.tolist(), vals.tolist(), strict=True)
    }

    triggered_stress: list[str] = []
    for raw_marker in explanation.toxicity_alert.stress_genes_triggered:
        sym = raw_marker.lstrip("+-").strip().upper()
        if sym and sym not in triggered_stress:
            triggered_stress.append(sym)
    triggered_set = set(triggered_stress)

    panel = index.manifest.get("szalai_panel")
    panel_set: set[str] = set()
    if isinstance(panel, Mapping):
        for g in panel.get("panel_genes_present") or ():
            panel_set.add(str(g).strip().upper())
    szalai_genes = triggered_set | panel_set

    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_group(genes: Sequence[str], role: str) -> None:
        for raw_g in genes:
            if len(nodes) >= limit:
                return
            sym = raw_g.strip().upper()
            if not sym or sym in seen:
                continue
            seen.add(sym)
            col = index.gene_to_col.get(sym)
            s1_w = float(s1_map.get(col, 0.0)) if col is not None else 0.0
            s2_lfc = (
                float(index.stage2_lfc[cand_row, col]) if col is not None else 0.0
            )
            nodes.append(
                {
                    "gene": sym,
                    "role": role,
                    "stage1_weight": s1_w if math.isfinite(s1_w) else 0.0,
                    "stage2_lfc": s2_lfc if math.isfinite(s2_lfc) else 0.0,
                    "is_szalai_stress": sym in szalai_genes,
                }
            )

    _add_group(explanation.leading_edge_up, "leading_edge_up")
    _add_group(explanation.leading_edge_down, "leading_edge_down")
    _add_group(explanation.aggravated_genes_up, "aggravated_up")
    _add_group(explanation.aggravated_genes_down, "aggravated_down")
    _add_group(triggered_stress, "szalai_stress")
    return nodes


def _sanitize_download_filename(filename: str | None) -> str:
    if filename is None:
        return "phenocel_report.html"
    cleaned = filename.strip()
    if _SAFE_FILENAME_RE.fullmatch(cleaned) and ".." not in cleaned:
        return cleaned
    return "phenocel_report.html"


def _sanitize_validation_errors(obj: Any) -> Any:
    """Recursively make FastAPI/Pydantic validation errors strictly JSON-safe."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return str(obj) if not math.isfinite(obj) else obj
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_validation_errors(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_validation_errors(v) for v in obj]
    return str(obj)


def _build_all_targets_missing_screening(
    index: ContextIndex,
    req: TargetRequest,
    missing_targets: list[str],
) -> ScreeningResponse:
    """Build a schema-valid empty ScreeningResponse when 0 Mode C targets exist in gene_vocab."""
    manifest = index.manifest
    raw_decoders = manifest.get("decoders_used")
    decoder_name: DecoderName = (
        cast(DecoderName, str(raw_decoders[0]))
        if isinstance(raw_decoders, Sequence)
        and not isinstance(raw_decoders, (str, bytes))
        and raw_decoders
        else index.metadata.decoder_used[0]
    )
    raw_conc = manifest.get("concentration_um")
    conc_val = (
        float(raw_conc)
        if isinstance(raw_conc, (int, float))
        and not isinstance(raw_conc, bool)
        and float(raw_conc) > 0.0
        else None
    )
    raw_repeats = manifest.get("n_repeats", 5)
    n_repeats = max(1, int(raw_repeats)) if not isinstance(raw_repeats, bool) else 5
    quantization = cast(QuantizationType, str(manifest.get("quantization", "bf16")))
    prov = ProvenanceBlock(
        model_id=str(manifest.get("model_id", "google/cellgemma-e4b")),
        model_revision=str(manifest["model_revision"]),
        context_id=index.context_id,
        cell_lineage=str(
            manifest.get("cell_lineage", CONTEXT_LINEAGE_MAP[index.context_id])
        ),
        decoder_name=decoder_name,
        backend_type="null",
        quantization=quantization,
        domain_status="in_distribution",
        prompt_sha256=None,
        index_version=index.index_version,
        concentration_um=conc_val,
        n_repeats=n_repeats,
        cache_hit=False,
    )
    diag = SearchDiagnosticsModel(
        context_id=index.context_id,
        index_version=index.index_version,
        mode="target_modulators",
        query_origin="target_modulation",
        direction=None,
        rank_metric="target_specificity",
        top_n=None,
        tau_calibration_method="same_decoder_catalog_percentile",
        strict_sign=req.strict_sign,
        max_promiscuity_filter=req.max_promiscuity,
        clinical_phases_filter=(
            list(req.clinical_phases) if req.clinical_phases is not None else None
        ),
        modalities_filter=list(req.modalities) if req.modalities is not None else None,
        exclude_high_toxicity=req.exclude_high_toxicity,
        n_candidates_total=index.n_perturbations,
        n_candidates_eligible=0,
        n_returned=0,
        n_query_genes_input=len(missing_targets),
        n_query_genes_matched=0,
        query_coverage=0.0,
        n_up_selected=0,
        n_down_selected=0,
        missing_genes=list(missing_targets),
        conflicting_genes=[],
        undersized_signature=False,
        undersized_warning=None,
        background_policy="same_decoder_catalog_percentile",
        background_n=0,
        mixed_modality_background_diagnostic=None,
        decoder_background_n=None,
        targets_missing=list(missing_targets),
    )
    missing_str = ", ".join(missing_targets)
    return ScreeningResponse(
        mode="mode_c_target_modulation",
        query_summary=(
            f"Mode C target modulation for {missing_str} ({req.direction}) in {index.context_id}"
        ),
        results=[],
        candidate_diagnostics=[],
        diagnostics=diag,
        target_basal_summaries=[],
        warnings=[
            f"Target gene(s) not present in {index.context_id} vocabulary: {missing_str}."
        ],
        provenance=prov,
        research_use_only_notice=RESEARCH_USE_ONLY_NOTICE,
    )


def _parse_cors_origins(cors_origins: Sequence[str] | None) -> list[str]:
    if cors_origins is not None:
        return [o.strip() for o in cors_origins if o.strip()]
    env_val = os.environ.get("PHENOCEL_CORS_ORIGINS", "").strip()
    if env_val:
        return [o.strip() for o in env_val.split(",") if o.strip()]
    return list(DEFAULT_CORS_ORIGINS)


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    service: PhenoCelService | None = None,
    spatial_dir: str | Path | None = None,
    benchmarks_path: str | Path | None = None,
    cohorts_path: str | Path | None = None,
    dist_dir: str | Path | None = None,
    offline: bool | None = None,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Create the stateless PhenoCel Spatial Atlas FastAPI application."""
    resolved_service = (
        service
        if service is not None
        else PhenoCelService(
            registry=_resolve_default_registry(offline=offline),
            offline=offline,
        )
    )
    resolved_spatial = Path(spatial_dir) if spatial_dir is not None else DEFAULT_SPATIAL_DIR
    resolved_bench = (
        Path(benchmarks_path) if benchmarks_path is not None else DEFAULT_BENCHMARKS_PATH
    )
    resolved_cohorts = (
        Path(cohorts_path) if cohorts_path is not None else DEFAULT_COHORTS_PATH
    )
    resolved_dist = Path(dist_dir) if dist_dir is not None else DEFAULT_DIST_DIR

    state = AtlasState(
        service=resolved_service,
        spatial_dir=resolved_spatial,
        benchmarks_path=resolved_bench,
        cohorts_path=resolved_cohorts,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.ensure_initialized()
        try:
            yield
        finally:
            await state.service.aclose()
            state.initialized = False

    fastapi_app = FastAPI(
        title="PhenoCel Spatial Atlas API",
        version=PHENOCEL_VERSION,
        description="Zero-GPU First inverse pharmacotranscriptomics web backend.",
        lifespan=lifespan,
    )
    fastapi_app.state.atlas = state

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_validation_errors(exc.errors())},
        )

    @fastapi_app.middleware("http")
    async def _security_headers_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy", SECURITY_CSP_VALUE)
        return response

    # ------------------------------------------------------------------
    # Endpoint 1: GET /api/health
    # ------------------------------------------------------------------

    @fastapi_app.get("/api/health")
    async def get_health() -> dict[str, Any]:
        state.ensure_initialized()
        status_val = (
            "ok"
            if len(state.contexts_ready) == len(VALID_CONTEXT_IDS)
            else "degraded"
        )
        return {
            "status": status_val,
            "version": PHENOCEL_VERSION,
            "offline": state.service.offline,
            "contexts_ready": list(state.contexts_ready),
            "spatial_sources": {
                ctx: sp.spatial_source for ctx, sp in state.spatial.items()
            },
            "torch_loaded": "torch" in sys.modules,
            "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
        }

    # ------------------------------------------------------------------
    # Endpoint 2: GET /api/catalog/{context_id}
    # ------------------------------------------------------------------

    @fastapi_app.get("/api/catalog/{context_id}")
    async def get_catalog(context_id: ContextId) -> dict[str, Any]:
        try:
            index, sp = state.get_ready_context(context_id)
        except IndexNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except IndexIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        cached = state.catalog_cache.get(context_id)
        if cached is not None:
            return cached

        meta = index.metadata
        smiles_col, inchikey_col = state.chem_cols[context_id]
        crispr_genes = sorted(
            (meta.gene_target[i] or meta.name[i]).strip().upper()
            for i in range(index.n_perturbations)
            if meta.modality[i] == "crispr_knockdown"
        )
        manifest = index.manifest
        manifest_summary: dict[str, Any] = {
            "cell_lineage": manifest.get(
                "cell_lineage", CONTEXT_LINEAGE_MAP[context_id]
            ),
            "umi_scale": manifest.get("umi_scale"),
            "n_perturbations": index.n_perturbations,
            "n_drugs": index.n_drugs,
            "n_crispr": index.n_crispr,
            "n_genes": index.n_genes,
            "concentration_um": manifest.get("concentration_um"),
            "n_repeats": manifest.get("n_repeats"),
            "model_id": manifest.get("model_id", "google/cellgemma-e4b"),
            "model_revision": manifest.get("model_revision"),
            "index_version": index.index_version,
            "szalai_panel": manifest.get("szalai_panel"),
        }
        payload: dict[str, Any] = {
            "context_id": context_id,
            "n_points": index.n_perturbations,
            "perturbation_id": list(meta.perturbation_id),
            "name": list(meta.name),
            "modality": list(meta.modality),
            "moa": list(meta.moa),
            "moa_group": list(sp.moa_group),
            "clinical_phase": list(meta.clinical_phase),
            "viability_stress_score": [float(v) for v in meta.viability_stress_score],
            "promiscuity_score": [float(v) for v in meta.promiscuity_score],
            "smiles_canonical": list(smiles_col),
            "inchikey": list(inchikey_col),
            "x": list(sp.x),
            "y": list(sp.y),
            "z": list(sp.z),
            "crispr_genes": crispr_genes,
            "gene_vocab": sorted(index.gene_vocab),
            "spatial_meta": {
                "algorithm": sp.algorithm,
                "params": sp.params,
                "quality_metrics": sp.quality_metrics,
                "spatial_source": sp.spatial_source,
            },
            "manifest_summary": manifest_summary,
            "guardrail_thresholds": {
                "stress_alert_z": STRESS_ALERT_Z,
                "stress_high_z": STRESS_HIGH_Z,
                "promiscuity_alert_threshold": PROMISCUITY_ALERT_THRESHOLD,
            },
            "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
        }
        state.catalog_cache[context_id] = payload
        return payload

    # ------------------------------------------------------------------
    # Endpoint 3: POST /api/search (Mode A)
    # ------------------------------------------------------------------

    @fastapi_app.post("/api/search")
    async def post_search(req: SearchRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            index, sp = state.get_ready_context(req.context_id)
            screening = state.service.search_phenocopies(
                gene_symbol=req.gene_symbol,
                perturbation_id=req.perturbation_id,
                context_id=req.context_id,
                direction=req.direction,
                top_k=req.top_k,
                rank_metric=req.rank_metric,
                top_n=req.top_n,
                strict_sign=req.strict_sign,
                max_promiscuity=req.max_promiscuity,
                modalities=req.modalities,
                clinical_phases=req.clinical_phases,
                exclude_high_toxicity=req.exclude_high_toxicity,
                max_matched_genes=req.max_matched_genes,
            )
            if req.gene_symbol is not None:
                query_row = index.crispr_row(req.gene_symbol)
            else:
                assert req.perturbation_id is not None
                query_row = index.resolve(req.perturbation_id)
        except IndexNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except IndexIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "screening": screening.model_dump(mode="json"),
            "query_row_index": query_row,
            "query_coords": [sp.x[query_row], sp.y[query_row], sp.z[query_row]],
            "elapsed_ms": elapsed_ms,
        }

    # ------------------------------------------------------------------
    # Endpoint 4: POST /api/reverse (Mode B + A1 Disease Pole)
    # ------------------------------------------------------------------

    @fastapi_app.post("/api/reverse")
    async def post_reverse(req: ReverseRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        state.ensure_initialized()

        up_genes: list[str] | None = req.up_genes
        down_genes: list[str] | None = req.down_genes
        lfc_map: dict[str, float] | None = req.lfc_map
        cohort_meta: dict[str, Any] | None = None
        effective_ctx: ContextId

        if req.cohort_id is not None:
            cid = req.cohort_id.strip().lower()
            cohort_entry = state.cohorts_by_id.get(cid)
            if cohort_entry is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown cohort_id {req.cohort_id!r}; available: "
                    f"{sorted(state.cohorts_by_id)}",
                )
            cohort_meta = dict(cohort_entry["meta"])
            up_genes = list(cohort_entry["up_genes"])
            down_genes = list(cohort_entry["down_genes"])
            effective_ctx = (
                req.context_id
                if req.context_id is not None
                else cast(ContextId, cohort_meta["context_id"])
            )
        else:
            effective_ctx = req.context_id if req.context_id is not None else "tahoe_solid"

        try:
            index, sp = state.get_ready_context(effective_ctx)
            screening = state.service.reverse_disease_signature(
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                context_id=effective_ctx,
                direction=req.direction,
                top_k=req.top_k,
                rank_metric=req.rank_metric,
                top_n=req.top_n,
                strict_sign=req.strict_sign,
                max_promiscuity=req.max_promiscuity,
                modalities=req.modalities,
                clinical_phases=req.clinical_phases,
                exclude_high_toxicity=req.exclude_high_toxicity,
                max_matched_genes=req.max_matched_genes,
            )
            disease_pole = _compute_disease_pole(
                service=state.service,
                index=index,
                spatial=sp,
                screening=screening,
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=lfc_map,
                context_id=effective_ctx,
                rank_metric=req.rank_metric,
                top_n=req.top_n,
                modalities=req.modalities,
            )
        except IndexNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except IndexIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        cross_lineage_summary: dict[str, Any] | None = None
        if req.include_cross_lineage_check:
            sibling_ctx: ContextId = (
                "k562_aligned" if effective_ctx == "tahoe_solid" else "tahoe_solid"
            )
            if sibling_ctx in state.contexts_ready:
                sib_resp = state.service.reverse_disease_signature(
                    up_genes=up_genes,
                    down_genes=down_genes,
                    lfc_map=lfc_map,
                    context_id=sibling_ctx,
                    direction=req.direction,
                    top_k=10,
                    rank_metric=req.rank_metric,
                    top_n=req.top_n,
                    strict_sign=req.strict_sign,
                    max_promiscuity=req.max_promiscuity,
                    modalities=req.modalities,
                    clinical_phases=req.clinical_phases,
                    exclude_high_toxicity=req.exclude_high_toxicity,
                    max_matched_genes=0,
                )
                primary_ids = {r.perturbation_id for r in screening.results}
                sib_ids = {r.perturbation_id for r in sib_resp.results}
                cross_lineage_summary = {
                    "sibling_context_id": sibling_ctx,
                    "available": True,
                    "top_hits": [
                        {
                            "name": r.name,
                            "perturbation_id": r.perturbation_id,
                            "tau_score": r.tau_score,
                            "severity": r.toxicity_alert.severity,
                        }
                        for r in sib_resp.results
                    ],
                    "overlap_in_top_k": len(primary_ids & sib_ids),
                    "overlap_perturbation_ids": sorted(primary_ids & sib_ids),
                    "coverage": sib_resp.diagnostics.query_coverage,
                }
            else:
                cross_lineage_summary = {
                    "sibling_context_id": sibling_ctx,
                    "available": False,
                    "top_hits": [],
                    "overlap_in_top_k": 0,
                    "overlap_perturbation_ids": [],
                    "coverage": 0.0,
                }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "screening": screening.model_dump(mode="json"),
            "disease_pole": disease_pole,
            "cohort_meta": cohort_meta,
            "cross_lineage_summary": cross_lineage_summary,
            "elapsed_ms": elapsed_ms,
        }

    # ------------------------------------------------------------------
    # Endpoint 5: POST /api/target (Mode C + A2 3D Decision Cube)
    # ------------------------------------------------------------------

    @fastapi_app.post("/api/target")
    async def post_target(req: TargetRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            index, _sp = state.get_ready_context(req.context_id)
            requested_syms = list(
                dict.fromkeys(
                    g.strip().upper()
                    for g in (
                        req.target_genes.keys()
                        if isinstance(req.target_genes, dict)
                        else req.target_genes
                    )
                )
            )
            any_present = any(sym in index.gene_to_col for sym in requested_syms)
            if not any_present:
                screening = _build_all_targets_missing_screening(
                    index, req, requested_syms
                )
            else:
                screening = state.service.find_target_modulators(
                    req.target_genes,
                    direction=req.direction,
                    context_id=req.context_id,
                    top_k=req.top_k,
                    strict_sign=req.strict_sign,
                    min_specificity=req.min_specificity,
                    max_promiscuity=req.max_promiscuity,
                    modalities=req.modalities,
                    clinical_phases=req.clinical_phases,
                    exclude_high_toxicity=req.exclude_high_toxicity,
                )
            decision_cube = _build_decision_cube(
                index=index,
                req=req,
                screening=screening,
            )
        except IndexNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except IndexIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "screening": screening.model_dump(mode="json"),
            "decision_cube": decision_cube,
            "elapsed_ms": elapsed_ms,
        }

    # ------------------------------------------------------------------
    # Endpoint 6: POST /api/explain
    # ------------------------------------------------------------------

    @fastapi_app.post("/api/explain")
    async def post_explain(req: ExplainRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        state.ensure_initialized()

        up_genes: list[str] | None = req.up_genes
        down_genes: list[str] | None = req.down_genes
        if req.cohort_id is not None:
            cid = req.cohort_id.strip().lower()
            cohort_entry = state.cohorts_by_id.get(cid)
            if cohort_entry is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown cohort_id {req.cohort_id!r}.",
                )
            up_genes = list(cohort_entry["up_genes"])
            down_genes = list(cohort_entry["down_genes"])

        try:
            index, _sp = state.get_ready_context(req.context_id)
            explanation = await state.service.explain_match(
                candidate_id=req.candidate_id,
                context_id=req.context_id,
                gene_symbol=req.gene_symbol,
                perturbation_id=req.perturbation_id,
                up_genes=up_genes,
                down_genes=down_genes,
                lfc_map=req.lfc_map,
                direction=req.direction,
                rank_metric=req.rank_metric,
                top_n=req.top_n,
                enrichment_provider=req.enrichment_provider,
                enrichr_library=req.enrichr_library,
                enrichment_top_n=req.enrichment_top_n,
                include_literature=req.include_literature,
                literature_page_size=req.literature_page_size,
                max_leading_edge=req.max_leading_edge,
            )
            gene_constellation = _build_gene_constellation(index, explanation)
            stringdb_url = build_stringdb_url(
                [*explanation.leading_edge_up, *explanation.leading_edge_down]
            )
        except IndexNotAvailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except IndexIntegrityError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "explanation": explanation.model_dump(mode="json"),
            "gene_constellation": gene_constellation,
            "stringdb_url": stringdb_url,
            "elapsed_ms": elapsed_ms,
        }

    # ------------------------------------------------------------------
    # Endpoint 7: POST /api/export-html (A5b: 2 MiB streaming cap, in-memory)
    # ------------------------------------------------------------------

    @fastapi_app.post("/api/export-html")
    async def post_export_html(request: Request) -> Response:
        buf = bytearray()
        async for chunk in request.stream():
            buf.extend(chunk)
            if len(buf) > MAX_EXPORT_HTML_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            f"Request payload exceeds maximum allowed size of "
                            f"{MAX_EXPORT_HTML_BYTES} bytes (2 MiB)."
                        )
                    },
                )

        def _reject_constant(token: str) -> Any:
            raise ValueError(f"Non-finite JSON constant not permitted: {token}")

        try:
            raw_obj = json.loads(buf.decode("utf-8"), parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {exc}") from exc

        try:
            req = ExportHtmlRequest.model_validate(raw_obj)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            html_str = build_html_report(
                req.payload,
                title=req.title,
                explanation=req.explanation,
            )
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        safe_name = _sanitize_download_filename(req.filename)
        return Response(
            content=html_str,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    # ------------------------------------------------------------------
    # Endpoint 8: GET /api/benchmarks
    # ------------------------------------------------------------------

    @fastapi_app.get("/api/benchmarks")
    async def get_benchmarks() -> dict[str, Any]:
        state.ensure_initialized()
        return state.benchmarks_summary

    # ------------------------------------------------------------------
    # Static SPA Serving (when app/web/dist/index.html exists)
    # ------------------------------------------------------------------

    if resolved_dist.is_dir() and (resolved_dist / "index.html").is_file():
        dist_root_resolved = resolved_dist.resolve()
        assets_dir = resolved_dist / "assets"
        if assets_dir.is_dir():
            fastapi_app.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="spa-assets",
            )

        @fastapi_app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            if full_path:
                candidate = (dist_root_resolved / full_path).resolve()
                try:
                    candidate.relative_to(dist_root_resolved)
                except ValueError as exc:
                    raise HTTPException(status_code=404, detail="Not found") from exc
                if candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(
                dist_root_resolved / "index.html",
                headers={"Cache-Control": "no-cache"},
            )

    return fastapi_app


app: FastAPI = create_app()

__all__ = [
    "AtlasState",
    "ExplainRequest",
    "ExportHtmlRequest",
    "MAX_EXPORT_HTML_BYTES",
    "ReverseRequest",
    "SearchRequest",
    "SpatialData",
    "TargetRequest",
    "app",
    "create_app",
]
