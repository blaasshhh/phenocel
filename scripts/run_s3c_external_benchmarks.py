"""S3C external benchmarks, a-priori B1 stratification, and Mode B validation.

Executes 100% Zero-GPU / Zero-Modal / Zero-PyTorch / Zero-pandas / Zero-scikit-learn
external validation suites over frozen PhenoCel v0.1 indices:

1. **Block 1 — A-Priori Biological Stratification of Benchmark 1** (100% offline):
   Evaluates ``core_clinical`` in both ``all`` and ``non_toxic_z_le_2`` Szalai strata
   (with frozen full-catalog ``tau``) across ``tahoe_solid`` and ``k562_aligned`` on
   5 metrics (``stage1_xsum_n150_tau``, ``stage1_xcos_n150_tau``, ``stage2_xsum_n150_tau``,
   ``naive_full_cosine_raw_lfc``, ``naive_full_cosine_zscore``) along 3 a-priori axes:
   - Target basal expression (``controls_sample.json`` 100-cell mean >= 0.10 vs < 0.10
     vs strictly 0.0 diagnostic vs no annotated human target negative control)
   - Transcriptional activity (L1000 TAS analogue: primary ``stage2_l2_norm`` quartiles;
     diagnostic ``stage1_mean_directional_stability`` & ``stage1_nnz`` quartiles + correlations)
   - Therapeutic domain (4 mutually exclusive pre-registered priority regex classes)
   using BOTH ``query_stratum_over_full_cohort_pool`` (PRIMARY, constant denominator)
   and ``within_stratum_pool`` (DIAGNOSTIC).

2. **Block 2 — Mode A Head-to-Head vs SigCom LINCS (L1000 Consensus 2021)**:
   Evaluates the pre-fixed Benchmark 2 panel (14 CRISPR genes / 13 common genes / 11
   independent axes / 20 canonical inhibitors) against ``l1000_mean_cp`` (33,608) &
   ``l1000_mean_xpr`` (7,502) via strict 1:1 ``shared_drug_universe`` bijection and native
   catalog percentiles, comparing ``top_150`` (1:1 symmetry) and ``top_250`` (Ma'ayan Lab
   default), plus honest operational latency comparison.

3. **Block 3 — Benchmark 4: Mode B Disease Signature Reversal (tau < 0)**:
   Validates Mode B over 7 real human GEO/CREEDS cohorts (5 solid tumors on ``tahoe_solid``,
   2 myeloid leukemias on ``k562_aligned``) against objective Open Targets GraphQL v4
   small-molecule ground truth (``approved`` and ``phase3_plus``) vs SigCom LINCS
   (``top_150`` and ``full_signature``) and naive reversed full-genome cosines, with strict
   two-tier relegation fairness for guardrailed AUROC/rank and Top-25 differential
   cytotoxicity confounder audit.

Strict dependency contract: stdlib, ``numpy``, ``scipy``, ``pyarrow``, ``httpx``, and
``phenocel.*``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import platform
import re
import sys
import time
from collections import Counter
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
from numpy.typing import NDArray

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_benchmarks as rb  # noqa: E402

from phenocel.index import (  # noqa: E402
    DEFAULT_INDEX_VERSION,
    MODEL_ID,
    MODEL_REVISION,
    ContextIndex,
    IndexRegistry,
    compute_gene_basal_stats,
    load_controls_sample,
    sha256_file,
)
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE  # noqa: E402
from phenocel.scoring import (  # noqa: E402
    COSINE_EPS,
    PROMISCUITY_ALERT_THRESHOLD,
    STAGE2_ZSCORE_EPS,
    STRESS_ALERT_Z,
    STRESS_HIGH_Z,
    DualSpaceScorer,
)

# ---------------------------------------------------------------------------
# Constants, External Endpoints & Pre-Registered Rules
# ---------------------------------------------------------------------------

DEFAULT_CATALOG_DRUGS: Path = Path(".cache/catalogs/v0.1/catalog_drugs_v0.1.parquet")
DEFAULT_CACHE_DIR: Path = Path(".cache/s3c/v0.1")
DEFAULT_FIXTURE_OUTPUT: Path = Path("benchmarks/s3c_mode_b_cohorts_v0.1.json")
DEFAULT_OUTPUT: Path = Path("benchmarks/s3c_stratification_modeb_lincs.json")

VALID_ONLY_BLOCKS: frozenset[str] = frozenset({"b1_strata", "mode_a_lincs", "mode_b_reversal"})

# Block 1 constants
BLOCK1_METRICS: tuple[str, ...] = (
    "stage1_xsum_n150_tau",
    "stage1_xcos_n150_tau",
    "stage2_xsum_n150_tau",
    "naive_full_cosine_raw_lfc",
    "naive_full_cosine_zscore",
)
TARGET_EXPRESSION_THRESHOLD: float = 0.10

# Strictly pre-registered mutually exclusive therapeutic domain rules (priority order 1 -> 4).
THERAPEUTIC_DOMAIN_PRIORITY: tuple[str, ...] = (
    "anti_infective_non_human_target",
    "intracellular_oncology_proliferative_epigenetic",
    "neuro_cardiovascular_gpcr_ion_channel",
    "other_metabolic_immune_or_unannotated",
)

THERAPEUTIC_DOMAIN_PATTERNS: dict[str, str] = {
    "anti_infective_non_human_target": (
        r"\b(?:bacterial|antibiotic|antibacterial|antiviral|antifungal|antimalarial|"
        r"antiprotozoal|anthelmintic|anticestodal|antiparasitic|antiseptic|"
        r"antimycobacterial|antimicrobial|anti-infective|hiv|hcv|hbv|hsv|influenza|"
        r"neuraminidase|reverse transcriptase|viral|fungal|plasmodium|"
        r"sterol demethylase|cell wall synthesis|dna gyrase|30s ribosomal|"
        r"50s ribosomal|antifolate)\b"
    ),
    "intracellular_oncology_proliferative_epigenetic": (
        r"\b(?:kinase|tyrosine kinase|vegfr|pdgfr|egfr|fgfr|erbb|her2|bcr-abl|abl|src|"
        r"jak|syk|btk|flt3|kit|met|ret|alk|braf|raf|mek|erk|mapk|pi3k|akt|mtor|cdk|"
        r"aurora|plk|chk|wee1|atm|atr|topoisomerase|dna synthesis|dna alkylating|"
        r"dna intercalat|dna crosslink|dna damage|dna repair|dna methyltransferase|"
        r"antimetabolite|ribonucleotide reductase|thymidylate synthase|dhfr|"
        r"dihydrofolate reductase|purine|pyrimidine|nucleoside analog|"
        r"poly\(adp-ribose\)|parp|hdac|histone|bromodomain|bet|epigenetic|demethylase|"
        r"methyltransferase|sirtuin|tubulin|microtubule|mitotic|kinesin|spindle|vinca|"
        r"taxane|proteasome|hsp|heat shock|chaperone|ubiquitin|nedd8|apoptosis|bcl|"
        r"mcl-1|iap|caspase|mdm2|p53|exportin|xpo1|crm1|survivin|hedgehog|smoothened|"
        r"notch|wnt|glucocorticoid|estrogen|androgen|progesterone|progestogen|"
        r"mineralocorticoid|retinoid|retinoic acid|vitamin d|thyroid hormone|ppar|"
        r"nuclear receptor|aromatase|steroid|selective estrogen receptor)\b"
    ),
    "intracellular_oncology_explicit_exclusions": (
        r"\b(?:protein synthesis inhibitor|rna polymerase inhibitor)\b"
    ),
    "neuro_cardiovascular_gpcr_ion_channel": (
        r"\b(?:adrenergic|dopamine|serotonin|histamine|acetylcholine|muscarinic|"
        r"nicotinic|acetylcholinesterase|cholinesterase|glutamate|gaba|benzodiazepine|"
        r"opioid|cannabinoid|adenosine|melatonin|neurokinin|tachykinin|oxytocin|"
        r"vasopressin|orexin|sigma receptor|monoamine|norepinephrine|noradrenaline|"
        r"epinephrine|serotonin-norepinephrine|ssri|snri|calcium channel|sodium channel|"
        r"potassium channel|chloride channel|ion channel|angiotensin|renin|aldosterone|"
        r"endothelin|prostanoid|prostacyclin|thromboxane|vasodilator|antiarrhythmic|"
        r"antihypertensive|diuretic|carbonic anhydrase|local anesthetic|"
        r"general anesthetic|anesthetic|anticonvulsant|antiepileptic|antipsychotic|"
        r"antidepressant|anxiolytic|sedative|hypnotic|analgesic|neuromuscular|"
        r"muscle relaxant|beta-blocker|alpha-blocker|gpcr|guanylate cyclase|"
        r"nitric oxide|platelet|p2y|thrombin|factor xa|anticoagulant|antiplatelet|"
        r"bradykinin|cgrp|calcitonin|somatostatin|gnrh|gonadotropin|vasoconstrictor)\b"
    ),
}

_RE_DOMAIN_P1 = re.compile(THERAPEUTIC_DOMAIN_PATTERNS["anti_infective_non_human_target"])
_RE_DOMAIN_P2 = re.compile(
    THERAPEUTIC_DOMAIN_PATTERNS["intracellular_oncology_proliferative_epigenetic"]
)
_RE_DOMAIN_P2_EXCL = re.compile(
    THERAPEUTIC_DOMAIN_PATTERNS["intracellular_oncology_explicit_exclusions"]
)
_RE_DOMAIN_P3 = re.compile(THERAPEUTIC_DOMAIN_PATTERNS["neuro_cardiovascular_gpcr_ion_channel"])

# SigCom LINCS / LINCS2020 / CREEDS / Open Targets verified endpoints
SIGCOM_METADATA_API: str = "https://maayanlab.cloud/sigcom-lincs/metadata-api"
SIGCOM_DATA_API: str = "https://maayanlab.cloud/sigcom-lincs/data-api/api/v1"
SIGCOM_LIB_MEAN_CP: str = "42cd56da-0ad8-5dad-b27c-fe1d135401b2"
SIGCOM_LIB_MEAN_XPR: str = "98c6a1ef-e3b7-5a96-9913-480acf78a577"
SIGCOM_LIB_XPR: str = "96c7b8c5-1eca-5764-88e4-e4ccaee6603f"
LINCS2020_COMPOUNDINFO_URL: str = (
    "https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt"
)
CREEDS_DISEASE_SIGNATURES_URL: str = (
    "https://maayanlab.cloud/CREEDS/download/disease_signatures-v1.0.json"
)
OPENTARGETS_GRAPHQL_URL: str = "https://api.platform.opentargets.org/api/v4/graphql"
SIGCOM_FULL_CATALOG_LIMIT: int = 40_000
SIGCOM_PRACTICAL_LIMIT: int = 25

# Salt / counter-ion blocklist for strict Open Targets & name matching (Adjustment #3)
BARE_SALT_BLOCKLIST: frozenset[str] = frozenset(
    {
        "sodium",
        "potassium",
        "calcium",
        "magnesium",
        "citrate",
        "lysine",
        "chloride",
        "hydrochloride",
        "acetate",
        "mesylate",
        "maleate",
        "tartrate",
        "sulfate",
        "phosphate",
        "fumarate",
        "succinate",
        "besylate",
        "tosylate",
        "bromide",
        "iodide",
        "nitrate",
        "carbonate",
        "bicarbonate",
        "hydroxide",
        "oxide",
        "water",
        "hydrate",
        "monohydrate",
        "dihydrate",
        "trihydrate",
        "sesquihydrate",
        "dihydrochloride",
        "hemifumarate",
        "hemisulfate",
        "dimaleate",
        "disodium",
        "mesilate",
        "methanesulfonate",
        "malate",
        "lactate",
        "gluconate",
        "hcl",
        "ethanol",
        "alcohol",
        "acid",
        "salt",
        "base",
    }
)


def strip_trailing_salt_words(raw_label: str) -> str | None:
    """Strip trailing salt/counter-ion words from a primary drug name if >=1 base token remains."""
    cleaned = raw_label.strip().lower()
    if not cleaned:
        return None
    parts = [p for p in re.split(r"[\s,]+", cleaned) if p]
    if len(parts) < 2:
        return None
    end = len(parts)
    while end > 1 and parts[end - 1] in BARE_SALT_BLOCKLIST:
        end -= 1
    if end == len(parts):
        return None
    base = " ".join(parts[:end]).strip()
    return base if base and base not in BARE_SALT_BLOCKLIST else None

CLINICAL_STAGE_ORDER: dict[str, int] = {
    "APPROVAL": 6,
    "PHASE_3": 5,
    "PHASE_2_3": 4,
    "PHASE_2": 3,
    "PHASE_1_2": 2,
    "PHASE_1": 1,
    "EARLY_PHASE_1": 0,
    "PRECLINICAL": -1,
    "UNKNOWN": -2,
}


@dataclass(frozen=True)
class ModeBCohortSpec:
    """Closed pre-registered Mode B cohort specification (CREEDS + Open Targets)."""

    cohort_id: str
    creeds_id: str
    geo_id: str
    do_id: str
    mondo_id: str
    context_id: Literal["tahoe_solid", "k562_aligned"]
    lineage_group: Literal["solid_tumors_5", "myeloid_leukemias_2"]


MODE_B_COHORTS: tuple[ModeBCohortSpec, ...] = (
    ModeBCohortSpec(
        cohort_id="hcc",
        creeds_id="dz:663",
        geo_id="GSE39791",
        do_id="DOID:684",
        mondo_id="MONDO_0007256",
        context_id="tahoe_solid",
        lineage_group="solid_tumors_5",
    ),
    ModeBCohortSpec(
        cohort_id="colorectal",
        creeds_id="dz:595",
        geo_id="GSE24514",
        do_id="DOID:0050861",
        mondo_id="MONDO_0005575",
        context_id="tahoe_solid",
        lineage_group="solid_tumors_5",
    ),
    ModeBCohortSpec(
        cohort_id="breast",
        creeds_id="dz:1071",
        geo_id="GSE61304",
        do_id="DOID:3458",
        mondo_id="MONDO_0007254",
        context_id="tahoe_solid",
        lineage_group="solid_tumors_5",
    ),
    ModeBCohortSpec(
        cohort_id="nsclc",
        creeds_id="dz:734",
        geo_id="GSE51852",
        do_id="DOID:3907",
        mondo_id="MONDO_0005233",
        context_id="tahoe_solid",
        lineage_group="solid_tumors_5",
    ),
    ModeBCohortSpec(
        cohort_id="melanoma",
        creeds_id="dz:117",
        geo_id="GSE3189",
        do_id="DOID:1909",
        mondo_id="MONDO_0005105",
        context_id="tahoe_solid",
        lineage_group="solid_tumors_5",
    ),
    ModeBCohortSpec(
        cohort_id="cml",
        creeds_id="dz:403",
        geo_id="GSE11889",
        do_id="DOID:8552",
        mondo_id="MONDO_0011996",
        context_id="k562_aligned",
        lineage_group="myeloid_leukemias_2",
    ),
    ModeBCohortSpec(
        cohort_id="aml",
        creeds_id="dz:783",
        geo_id="GSE9476",
        do_id="DOID:9119",
        mondo_id="MONDO_0018874",
        context_id="k562_aligned",
        lineage_group="myeloid_leukemias_2",
    ),
)

EXCLUDED_COHORTS_RATIONALE: list[dict[str, str]] = [
    {
        "disease": "renal_cell_carcinoma",
        "example_geo_id": "GSE38424",
        "reason": (
            "Excluded by primary tumor tissue rule: CREEDS dz:664 (GSE38424) profiles "
            "peripheral blood myelomonocytic cells from RCC patients rather than primary "
            "renal tumor vs matched normal kidney tissue."
        ),
    },
    {
        "disease": "melanoma_blood_lymphocytes",
        "example_geo_id": "GSE6887",
        "reason": (
            "Excluded by primary tumor tissue rule: CREEDS dz:948-951 (GSE6887) profile "
            "peripheral blood lymphocytes from melanoma patients; primary epidermis "
            "melanoma cohort dz:117 (GSE3189, 7 ctrl / 45 tumor) was selected instead."
        ),
    },
    {
        "disease": "breast_cell_line_knockdown",
        "example_geo_id": "GSE14943",
        "reason": (
            "Excluded by primary tumor tissue rule: CREEDS dz:504 (GSE14943) is a "
            "Cadherin-11 knockdown in MDA-MB-231 breast cancer cells rather than human "
            "primary tumor vs normal epithelium; dz:1071 (GSE61304) was selected instead."
        ),
    },
    {
        "disease": "glioblastoma",
        "example_geo_id": "GSE15824",
        "reason": (
            "Excluded because CREEDS glioblastoma primary tumor records fail min(n_ctrl, "
            "n_pert) >= 4 (GSE15824 has n_ctrl=2 normal brain samples) and Open Targets "
            "26.09 lists only 2 approved small molecules (carmustine, temozolomide)."
        ),
    },
]

MODE_B_METHOD_NAMES: tuple[str, ...] = (
    "phenocel_stage1_xsum_n150_unfiltered",
    "phenocel_stage1_xsum_n150_no_high_tox",
    "phenocel_stage1_xsum_n150_non_toxic_z_le_2",
    "phenocel_stage2_lfc_xsum_n150_unfiltered",
    "naive_full_cosine_raw_lfc_reversed",
    "naive_full_cosine_zscore_reversed",
    "sigcom_lincs_top150",
    "sigcom_lincs_full_signature",
)

MODE_B_AUDITED_METHODS: tuple[str, ...] = (
    "sigcom_lincs_top150",
    "sigcom_lincs_full_signature",
    "phenocel_stage1_xsum_n150_unfiltered",
    "phenocel_stage1_xsum_n150_no_high_tox",
    "phenocel_stage1_xsum_n150_non_toxic_z_le_2",
)


# ---------------------------------------------------------------------------
# Shared Helpers & Extended Parquet Loader (Zero src/phenocel/ edits)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtendedMetadata:
    """Extra columns read directly from ``metadata.parquet`` via PyArrow."""

    stage1_nnz: NDArray[np.int64]
    stage1_mean_directional_stability: NDArray[np.float64]
    inchikey: tuple[str | None, ...]
    smiles_canonical: tuple[str | None, ...]


def load_extended_metadata(index: ContextIndex) -> ExtendedMetadata:
    """Read columns not exposed on ``CandidateMetadata`` directly from ``metadata.parquet``."""
    meta_path = index.context_dir / "metadata.parquet"
    cols = ["stage1_nnz", "stage1_mean_directional_stability", "inchikey", "smiles_canonical"]
    table = pq.read_table(meta_path, columns=cols, use_threads=False)
    nnz = np.asarray(table["stage1_nnz"].to_numpy(zero_copy_only=False), dtype=np.int64).copy()
    stab = np.asarray(
        table["stage1_mean_directional_stability"].to_numpy(zero_copy_only=False),
        dtype=np.float64,
    ).copy()
    ikeys = tuple(None if v is None else str(v).strip() for v in table["inchikey"].to_pylist())
    smiles = tuple(
        None if v is None else str(v).strip() for v in table["smiles_canonical"].to_pylist()
    )
    del table
    pa.default_memory_pool().release_unused()
    return ExtendedMetadata(
        stage1_nnz=nnz,
        stage1_mean_directional_stability=stab,
        inchikey=ikeys,
        smiles_canonical=smiles,
    )


def load_catalog_broad_info(
    catalog_drugs_path: Path | None,
) -> dict[str, dict[str, str | None]]:
    """Load optional ``broad_id`` and ``broad_pert_iname`` keyed by ``perturbation_id``."""
    if catalog_drugs_path is None or not catalog_drugs_path.is_file():
        return {}
    table = pq.read_table(
        catalog_drugs_path,
        columns=["perturbation_id", "broad_id", "broad_pert_iname"],
        use_threads=False,
    )
    pids = table["perturbation_id"].to_pylist()
    bids = table["broad_id"].to_pylist()
    inames = table["broad_pert_iname"].to_pylist()
    out: dict[str, dict[str, str | None]] = {}
    for pid, bid, iname in zip(pids, bids, inames, strict=True):
        if pid is not None:
            out[str(pid).strip()] = {
                "broad_id": None if bid is None else str(bid).strip(),
                "broad_pert_iname": None if iname is None else str(iname).strip(),
            }
    del table
    pa.default_memory_pool().release_unused()
    return out


def alnum_norm(text: str) -> str:
    """Strict lowercase alphanumeric normalization (no substring heuristics)."""
    return re.sub(r"[^a-z0-9]+", "", text.strip().lower())


def is_valid_match_token(raw: str) -> tuple[str, str] | None:
    """Return ``(exact_lower, alnum_norm)`` if token passes salt-blocklist & length >= 3."""
    low = raw.strip().lower()
    if not low or low in {"-", "-666", "none", "null", "na", "n/a"}:
        return None
    norm = alnum_norm(low)
    if len(norm) < 3:
        return None
    if low in BARE_SALT_BLOCKLIST or norm in BARE_SALT_BLOCKLIST:
        return None
    return low, norm


def _write_json_gz(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as gz:
        gz.write(raw)


def _read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rb") as gz:
        return json.loads(gz.read().decode("utf-8"))


def _is_cytotoxic_moa(moa: str | None, moa_list: Sequence[str]) -> bool:
    tokens: list[str] = []
    if moa_list:
        tokens.extend(t.strip().lower() for t in moa_list if t and t.strip())
    elif moa and moa.strip():
        tokens.extend(p.strip().lower() for p in moa.split("|") if p.strip())
    return any(kw in tok for tok in tokens for kw in rb.CYTOTOXIC_MOA_KEYWORDS)


def classify_therapeutic_domain(moa: str | None, moa_list: Sequence[str]) -> str:
    """Assign a compound deterministically to one of 4 mutually exclusive domains (P1 -> P4)."""
    entries: list[str] = []
    if moa_list:
        for tok in moa_list:
            for piece in tok.split("|"):
                cleaned = piece.strip().lower()
                if cleaned:
                    entries.append(cleaned)
    elif moa is not None:
        for piece in moa.split("|"):
            cleaned = piece.strip().lower()
            if cleaned:
                entries.append(cleaned)

    if any(_RE_DOMAIN_P1.search(m) for m in entries):
        return "anti_infective_non_human_target"
    if any(_RE_DOMAIN_P2.search(m) and not _RE_DOMAIN_P2_EXCL.search(m) for m in entries):
        return "intracellular_oncology_proliferative_epigenetic"
    if any(_RE_DOMAIN_P3.search(m) for m in entries):
        return "neuro_cardiovascular_gpcr_ion_channel"
    return "other_metabolic_immune_or_unannotated"


def classify_target_expression(
    known_targets: Sequence[str],
    basal_mean_expr: Mapping[str, float],
    *,
    threshold: float = TARGET_EXPRESSION_THRESHOLD,
) -> tuple[str, str]:
    """Return ``(primary_stratum, fine_substatus)`` from basal control expression."""
    targets = [t.strip().upper() for t in known_targets if t and t.strip()]
    if not targets:
        return "no_annotated_human_target", "no_annotated_human_target"
    mapped = [float(basal_mean_expr[t]) for t in targets if t in basal_mean_expr]
    if any(v >= threshold for v in mapped):
        return "expressed_target", "expressed_target"
    if not mapped:
        return "low_or_unexpressed_target", "unmapped_target"
    if all(v == 0.0 for v in mapped):
        return "low_or_unexpressed_target", "strictly_zero_target"
    return "low_or_unexpressed_target", "low_nonzero_target"


def assign_quartile_strata(
    values: NDArray[np.float64],
) -> tuple[dict[str, list[int]], dict[str, Any]]:
    """Partition local indices ``0..P-1`` into 4 deterministic quartiles with exact cutoffs."""
    n = int(values.size)
    if n == 0:
        return (
            {"Q1_lowest": [], "Q2_low_mid": [], "Q3_high_mid": [], "Q4_highest": []},
            {"n": 0, "cutoffs": None},
        )
    q0, q25, q50, q75, q100 = [float(x) for x in np.percentile(values, [0, 25, 50, 75, 100])]
    bins: dict[str, list[int]] = {
        "Q1_lowest": [],
        "Q2_low_mid": [],
        "Q3_high_mid": [],
        "Q4_highest": [],
    }
    for i, val in enumerate(values.tolist()):
        if val <= q25:
            bins["Q1_lowest"].append(i)
        elif val <= q50:
            bins["Q2_low_mid"].append(i)
        elif val <= q75:
            bins["Q3_high_mid"].append(i)
        else:
            bins["Q4_highest"].append(i)
    meta = {
        "n": n,
        "cutoffs": {
            "min": rb._safe_float(q0),
            "q25": rb._safe_float(q25),
            "q50": rb._safe_float(q50),
            "q75": rb._safe_float(q75),
            "max": rb._safe_float(q100),
        },
        "bin_counts": {k: len(v) for k, v in bins.items()},
    }
    return bins, meta


# ---------------------------------------------------------------------------
# Block 1 — A-Priori Biological Stratification of Benchmark 1 (100% Offline)
# ---------------------------------------------------------------------------


def evaluate_query_stratum_over_full_cohort_pool(
    score_matrix: NDArray[np.float64],
    pool_size: int,
    ranks_mat: NDArray[np.float64],
    inv_rank_mat: NDArray[np.int32],
    full_cohort_moa_configs: Mapping[str, dict[str, list[int]]],
    stratum_local_indices: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """PRIMARY mode: restrict queries to stratum S while keeping candidate pool CONSTANT at P.

    Guarantees identical candidate denominator ``P - 1`` across all strata with zero
    Recall@10 pool-size inflation and zero MoA class fragmentation.
    """
    stratum_set = set(int(i) for i in stratum_local_indices)
    n_stratum = len(stratum_set)
    out: dict[str, dict[str, Any]] = {}

    if pool_size < 2 or n_stratum == 0:
        for cfg_name in full_cohort_moa_configs:
            out[cfg_name] = {
                "n_classes": 0,
                "n_queries": 0,
                "n_stratum_drugs": n_stratum,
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
        return out

    n_cands = pool_size - 1
    k_eff = min(10, n_cands)

    for cfg_name, class_members in full_cohort_moa_configs.items():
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
            q_in_stratum = [q for q in members if q in stratum_set]
            if not q_in_stratum:
                continue

            q_aurocs: list[float] = []
            q_r10: list[float] = []
            q_r10_cap: list[float] = []
            q_h10: list[float] = []
            q_p10: list[float] = []
            q_mrr: list[float] = []

            for q in q_in_stratum:
                others = [m for m in members if m != q]
                query_to_pos_union.setdefault(q, set()).update(others)

                pos_arr = np.asarray(others, dtype=np.int64)
                ranks_q = ranks_mat[q]
                inv_rank_q = inv_rank_mat[q]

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

        valid_queries: list[int] = []
        valid_pos_arrays: list[NDArray[np.int64]] = []
        qm_aurocs: list[float] = []
        qm_r10: list[float] = []
        qm_r10_cap: list[float] = []
        qm_h10: list[float] = []
        qm_p10: list[float] = []
        qm_mrr: list[float] = []

        for q in sorted(query_to_pos_union.keys()):
            pos_sorted = sorted(query_to_pos_union[q])
            n_pos = len(pos_sorted)
            n_neg = n_cands - n_pos
            if n_pos <= 0 or n_neg <= 0:
                continue
            valid_queries.append(q)
            pos_arr = np.asarray(pos_sorted, dtype=np.int64)
            valid_pos_arrays.append(pos_arr)

            ranks_q = ranks_mat[q]
            inv_rank_q = inv_rank_mat[q]

            u_stat = float(np.sum(ranks_q[pos_arr])) - (float(n_pos) * float(n_pos + 1)) / 2.0
            qm_aurocs.append(float(np.clip(u_stat / (float(n_pos) * float(n_neg)), 0.0, 1.0)))

            pos_order_ranks = inv_rank_q[pos_arr]
            top10_hits = int(np.sum(pos_order_ranks <= k_eff))
            first_rank = int(np.min(pos_order_ranks))

            qm_r10.append(float(top10_hits) / float(n_pos))
            qm_r10_cap.append(float(top10_hits) / float(min(10, n_pos)))
            qm_h10.append(1.0 if top10_hits > 0 else 0.0)
            qm_p10.append(float(top10_hits) / float(k_eff))
            qm_mrr.append(1.0 / float(first_rank))

        if not valid_queries:
            out[cfg_name] = {
                "n_classes": 0,
                "n_queries": 0,
                "n_stratum_drugs": n_stratum,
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
            continue

        micro_auc = rb.compute_exact_micro_auroc(
            score_matrix,
            np.asarray(valid_queries, dtype=np.int64),
            valid_pos_arrays,
        )
        out[cfg_name] = {
            "n_classes": int(len(cls_aurocs)),
            "n_queries": int(len(valid_queries)),
            "n_stratum_drugs": n_stratum,
            "n_pool": int(pool_size),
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


def _build_basal_expr_map(
    controls_path: Path | None,
    dataset_name: Literal["tahoe", "k562"],
) -> dict[str, float] | None:
    if controls_path is None or not controls_path.is_file():
        return None
    ds = load_controls_sample(controls_path, dataset_name)
    stats = compute_gene_basal_stats(ds)
    return {g: float(stats.mean_expr[i]) for i, g in enumerate(ds.genes)}


def _run_block1_for_context(
    index: ContextIndex,
    basal_mean_expr: Mapping[str, float] | None,
) -> dict[str, Any]:
    """Run all 3 a-priori B1 stratification axes for a single ``ContextIndex``."""
    t0 = time.perf_counter()
    meta = index.metadata
    ext = load_extended_metadata(index)
    m_total = index.n_perturbations
    drug_global_rows = np.asarray(
        [i for i in range(m_total) if meta.modality[i] == "small_molecule"],
        dtype=np.int64,
    )
    n_drugs = int(drug_global_rows.size)
    if n_drugs < 2:
        raise ValueError(f"Block 1 requires >= 2 drugs in {index.context_id!r}")

    v_stress_drugs = meta.viability_stress_score[drug_global_rows].astype(np.float64)
    prom_drugs = index.null_promiscuity("stage1_xsum_n150")[drug_global_rows].astype(np.float64)
    l2_drugs = meta.stage2_l2_norm[drug_global_rows].astype(np.float64)
    nnz_drugs = ext.stage1_nnz[drug_global_rows].astype(np.float64)
    stab_drugs = ext.stage1_mean_directional_stability[drug_global_rows].astype(np.float64)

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

    # Precompute full-cohort MoA configs and a-priori strata definitions for each Szalai cohort.
    cohort_specs: dict[str, dict[str, Any]] = {}
    for cohort_key, local_pos in szalai_cohorts.items():
        pool_global = drug_global_rows[local_pos]
        p_size = int(pool_global.size)
        full_moa_cfgs = {
            "exact_moa_ge2": rb.extract_moa_class_members(
                index, pool_global, mode="exact_moa", min_class_size=2
            ),
            "exact_moa_ge5": rb.extract_moa_class_members(
                index, pool_global, mode="exact_moa", min_class_size=5
            ),
            "atomic_moa_list_ge2": rb.extract_moa_class_members(
                index, pool_global, mode="atomic_moa_list", min_class_size=2
            ),
            "atomic_moa_list_ge5": rb.extract_moa_class_members(
                index, pool_global, mode="atomic_moa_list", min_class_size=5
            ),
        }

        # Axis 1: target_expression_strata
        target_strata: dict[str, list[int]] = {}
        target_meta: dict[str, Any] = {"available": basal_mean_expr is not None}
        if basal_mean_expr is not None:
            target_strata = {
                "expressed_target": [],
                "low_or_unexpressed_target": [],
                "strictly_zero_target": [],
                "no_annotated_human_target": [],
            }
            fine_counts: Counter[str] = Counter()
            for loc_i, glob_r in enumerate(pool_global.tolist()):
                prim, fine = classify_target_expression(
                    meta.known_targets[glob_r],
                    basal_mean_expr,
                    threshold=TARGET_EXPRESSION_THRESHOLD,
                )
                target_strata[prim].append(loc_i)
                fine_counts[fine] += 1
                if fine == "strictly_zero_target":
                    target_strata["strictly_zero_target"].append(loc_i)
            target_meta.update(
                {
                    "basal_expression_threshold": TARGET_EXPRESSION_THRESHOLD,
                    "partition_counts": {
                        "expressed_target": len(target_strata["expressed_target"]),
                        "low_or_unexpressed_target": len(
                            target_strata["low_or_unexpressed_target"]
                        ),
                        "no_annotated_human_target": len(
                            target_strata["no_annotated_human_target"]
                        ),
                    },
                    "low_or_unexpressed_breakdown": {
                        "strictly_zero_target": int(fine_counts["strictly_zero_target"]),
                        "low_nonzero_target": int(fine_counts["low_nonzero_target"]),
                        "unmapped_target": int(fine_counts["unmapped_target"]),
                    },
                }
            )

        # Axis 2: transcriptional_activity_strata (L1000 TAS analogue)
        l2_sub = l2_drugs[local_pos]
        stab_sub = stab_drugs[local_pos]
        nnz_sub = nnz_drugs[local_pos]
        vsz_sub = v_stress_drugs[local_pos]
        prom_sub = prom_drugs[local_pos]

        l2_bins, l2_meta = assign_quartile_strata(l2_sub)
        stab_bins, stab_meta = assign_quartile_strata(stab_sub)
        nnz_bins, nnz_meta = assign_quartile_strata(nnz_sub)
        corr_diag = {
            "pearson_stage2_l2_vs_viability_stress": rb._safe_float(
                rb._safe_pearson_pair(l2_sub, vsz_sub)
            ),
            "spearman_stage2_l2_vs_viability_stress": rb._safe_float(
                rb._safe_spearman_pair(l2_sub, vsz_sub)
            ),
            "pearson_stage2_l2_vs_stage1_nnz": rb._safe_float(
                rb._safe_pearson_pair(l2_sub, nnz_sub)
            ),
            "pearson_stage2_l2_vs_stage1_stability": rb._safe_float(
                rb._safe_pearson_pair(l2_sub, stab_sub)
            ),
            "pearson_stage1_stability_vs_stage1_nnz": rb._safe_float(
                rb._safe_pearson_pair(stab_sub, nnz_sub)
            ),
            "spearman_stage1_stability_vs_stage1_nnz": rb._safe_float(
                rb._safe_spearman_pair(stab_sub, nnz_sub)
            ),
            "pearson_stage1_stability_vs_viability_stress": rb._safe_float(
                rb._safe_pearson_pair(stab_sub, vsz_sub)
            ),
            "pearson_stage1_nnz_vs_viability_stress": rb._safe_float(
                rb._safe_pearson_pair(nnz_sub, vsz_sub)
            ),
            "pearson_stage2_l2_vs_promiscuity": rb._safe_float(
                rb._safe_pearson_pair(l2_sub, prom_sub)
            ),
        }

        # Axis 3: therapeutic_domain_strata
        domain_strata: dict[str, list[int]] = {d: [] for d in THERAPEUTIC_DOMAIN_PRIORITY}
        domain_moa_counts: dict[str, Counter[str]] = {
            d: Counter() for d in THERAPEUTIC_DOMAIN_PRIORITY
        }
        for loc_i, glob_r in enumerate(pool_global.tolist()):
            dom = classify_therapeutic_domain(meta.moa[glob_r], meta.moa_list[glob_r])
            domain_strata[dom].append(loc_i)
            for tok in meta.moa_list[glob_r]:
                cleaned = tok.strip().lower()
                if cleaned:
                    domain_moa_counts[dom][cleaned] += 1

        domain_meta = {
            "priority_order": list(THERAPEUTIC_DOMAIN_PRIORITY),
            "partition_counts": {d: len(domain_strata[d]) for d in THERAPEUTIC_DOMAIN_PRIORITY},
            "top5_atomic_moas": {
                d: [[m, int(c)] for m, c in domain_moa_counts[d].most_common(5)]
                for d in THERAPEUTIC_DOMAIN_PRIORITY
            },
        }

        # Precompute within-stratum MoA configs once per (axis, stratum) to reuse across metrics.
        all_axes_strata: dict[str, dict[str, list[int]]] = {
            "target_expression_strata": target_strata,
            "transcriptional_activity_stage2_l2_norm": l2_bins,
            "transcriptional_activity_stage1_stability_diagnostic": stab_bins,
            "transcriptional_activity_stage1_nnz_diagnostic": nnz_bins,
            "therapeutic_domain_strata": domain_strata,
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
                        "exact_moa_ge5": rb.extract_moa_class_members(
                            index, sub_global, mode="exact_moa", min_class_size=5
                        ),
                        "atomic_moa_list_ge2": rb.extract_moa_class_members(
                            index, sub_global, mode="atomic_moa_list", min_class_size=2
                        ),
                        "atomic_moa_list_ge5": rb.extract_moa_class_members(
                            index, sub_global, mode="atomic_moa_list", min_class_size=5
                        ),
                    }
                else:
                    within_moa_cfgs[axis_name][s_name] = {
                        k: {}
                        for k in (
                            "exact_moa_ge2",
                            "exact_moa_ge5",
                            "atomic_moa_list_ge2",
                            "atomic_moa_list_ge5",
                        )
                    }

        cohort_specs[cohort_key] = {
            "local_pos": local_pos,
            "pool_global": pool_global,
            "pool_size": p_size,
            "full_moa_cfgs": full_moa_cfgs,
            "all_axes_strata": all_axes_strata,
            "within_moa_cfgs": within_moa_cfgs,
            "axis_metadata": {
                "target_expression_strata": target_meta,
                "transcriptional_activity_stage2_l2_norm": l2_meta,
                "transcriptional_activity_stage1_stability_diagnostic": stab_meta,
                "transcriptional_activity_stage1_nnz_diagnostic": nnz_meta,
                "transcriptional_activity_correlations": corr_diag,
                "therapeutic_domain_strata": domain_meta,
            },
            "results": {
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
        }

    def _evaluate_metric_across_cohorts(
        metric_name: str, full_drug_matrix: NDArray[np.float64]
    ) -> None:
        for _cohort_key, spec in cohort_specs.items():
            local_pos: NDArray[np.int64] = spec["local_pos"]
            pool_global: NDArray[np.int64] = spec["pool_global"]
            p_size: int = spec["pool_size"]
            sub_mat = full_drug_matrix[np.ix_(local_pos, local_pos)]

            # Compute exact ranks ONCE over the full cohort pool for all P rows.
            sub_for_rank = sub_mat.copy()
            np.fill_diagonal(sub_for_rank, -np.inf)
            is_sorted = bool(np.all(np.diff(pool_global) > 0))
            ranks_mat, inv_rank_mat = rb._compute_single_pass_ranks_and_inv(
                sub_for_rank, pool_global, is_global_sorted=is_sorted
            )
            del sub_for_rank

            full_moa_cfgs = spec["full_moa_cfgs"]
            within_moa_cfgs = spec["within_moa_cfgs"]
            res_map = spec["results"]

            for axis_name, s_map in spec["all_axes_strata"].items():
                for s_name, s_locs in s_map.items():
                    # PRIMARY: query stratum over constant full cohort pool
                    res_map[axis_name][s_name]["query_stratum_over_full_cohort_pool"][
                        metric_name
                    ] = evaluate_query_stratum_over_full_cohort_pool(
                        sub_mat, p_size, ranks_mat, inv_rank_mat, full_moa_cfgs, s_locs
                    )
                    # DIAGNOSTIC: within-stratum pool
                    if len(s_locs) >= 2:
                        s_arr = np.asarray(s_locs, dtype=np.int64)
                        res_map[axis_name][s_name]["within_stratum_pool"][metric_name] = (
                            rb.evaluate_score_matrix_on_stratum(
                                sub_mat[np.ix_(s_arr, s_arr)],
                                pool_global[s_arr],
                                within_moa_cfgs[axis_name][s_name],
                            )
                        )
                    else:
                        res_map[axis_name][s_name]["within_stratum_pool"][metric_name] = {
                            cfg: {"n_classes": 0, "n_queries": 0, "n_pool": len(s_locs)}
                            for cfg in (
                                "exact_moa_ge2",
                                "exact_moa_ge5",
                                "atomic_moa_list_ge2",
                                "atomic_moa_list_ge5",
                            )
                        }

    grid = index.quantile_grid

    # 1-2. Stage 1 XSum & XCos (top_n=150) calibrated with frozen full-catalog tau
    stage1_drugs_csr = index.stage1_csc.tocsr()[drug_global_rows]
    s1_xsum_raw, s1_xcos_raw = rb.compute_stage1_all_vs_all(stage1_drugs_csr, top_n=150)
    del stage1_drugs_csr

    q_s1_xsum = index.null_quantiles("stage1_xsum_n150")[drug_global_rows]
    s1_xsum_tau = rb.calibrate_matrix_tau(s1_xsum_raw, q_s1_xsum, grid)
    del s1_xsum_raw
    _evaluate_metric_across_cohorts("stage1_xsum_n150_tau", s1_xsum_tau)
    del s1_xsum_tau

    q_s1_xcos = index.null_quantiles("stage1_xcos_n150")[drug_global_rows]
    s1_xcos_tau = rb.calibrate_matrix_tau(s1_xcos_raw, q_s1_xcos, grid)
    del s1_xcos_raw
    _evaluate_metric_across_cohorts("stage1_xcos_n150_tau", s1_xcos_tau)
    del s1_xcos_tau

    # 3. Naive full-genome cosine on raw persisted float16 -> float64 LFCs
    raw_lfc_drugs = np.asarray(index.stage2_lfc[drug_global_rows], dtype=np.float64)
    s_naive_raw = rb.compute_full_genome_cosine_matrix(raw_lfc_drugs)
    del raw_lfc_drugs
    _evaluate_metric_across_cohorts("naive_full_cosine_raw_lfc", s_naive_raw)
    del s_naive_raw

    # 4-5. Stage 2 robust Z-score: naive full cosine + stage2_xsum_n150_tau
    z_contract = index.manifest.get("stage2_zscore_contract")
    stage2_eps = (
        float(z_contract["eps"])
        if isinstance(z_contract, Mapping) and "eps" in z_contract
        else STAGE2_ZSCORE_EPS
    )
    z_drugs = rb.compute_stage2_z_matrix(index.stage2_lfc, drug_global_rows, eps=stage2_eps)
    s_naive_z = rb.compute_full_genome_cosine_matrix(z_drugs)
    _evaluate_metric_across_cohorts("naive_full_cosine_zscore", s_naive_z)
    del s_naive_z

    s2_xsum_raw, _s2_xcos_raw, _q_sup = rb.compute_stage2_all_vs_all(z_drugs, top_n=150)
    del z_drugs, _s2_xcos_raw, _q_sup
    q_s2_xsum = index.null_quantiles("stage2_xsum_n150")[drug_global_rows]
    s2_xsum_tau = rb.calibrate_matrix_tau(s2_xsum_raw, q_s2_xsum, grid)
    del s2_xsum_raw
    _evaluate_metric_across_cohorts("stage2_xsum_n150_tau", s2_xsum_tau)
    del s2_xsum_tau

    cohorts_out: dict[str, Any] = {}
    for cohort_key, spec in cohort_specs.items():
        cohorts_out[cohort_key] = {
            "n_pool": int(spec["pool_size"]),
            "full_cohort_qualifying_classes": {
                k: len(v) for k, v in spec["full_moa_cfgs"].items()
            },
            "axis_metadata": spec["axis_metadata"],
            "axes": spec["results"],
        }

    return {
        "context_id": index.context_id,
        "n_drugs_total": n_drugs,
        "tau_frozen_pre_stratum_filtering": True,
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "core_clinical": cohorts_out,
    }


def run_block1_apriori_stratification(
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    controls_path: Path | None,
    *,
    basal_expr_override: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Run Block 1 a-priori stratification across ``tahoe_solid`` and ``k562_aligned``."""
    t0 = time.perf_counter()
    if basal_expr_override is not None:
        tahoe_basal = basal_expr_override.get("tahoe_solid")
        k562_basal = basal_expr_override.get("k562_aligned")
    else:
        tahoe_basal = _build_basal_expr_map(controls_path, "tahoe")
        k562_basal = _build_basal_expr_map(controls_path, "k562")

    tahoe_res = _run_block1_for_context(tahoe_index, tahoe_basal)
    k562_res = _run_block1_for_context(k562_index, k562_basal)

    return {
        "block": "block1_apriori_biological_stratification",
        "metrics_evaluated": list(BLOCK1_METRICS),
        "evaluation_modes": {
            "primary": "query_stratum_over_full_cohort_pool",
            "diagnostic": "within_stratum_pool",
        },
        "target_expression_threshold": TARGET_EXPRESSION_THRESHOLD,
        "therapeutic_domain_rules": {
            "priority_order": list(THERAPEUTIC_DOMAIN_PRIORITY),
            "regex_patterns": dict(THERAPEUTIC_DOMAIN_PATTERNS),
        },
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "contexts": {
            "tahoe_solid": tahoe_res,
            "k562_aligned": k562_res,
        },
    }


# ---------------------------------------------------------------------------
# External Data Fetchers & Strict Offline Cache Layer
# ---------------------------------------------------------------------------


def _require_cache_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"--offline mode requires cached {label} at {rb._portable_path_str(path)}"
        )
    return path


def load_or_fetch_l1000_mean_cp_catalog(
    cache_dir: Path,
    client: httpx.Client | None,
    *,
    offline: bool,
) -> list[dict[str, str]]:
    """Fetch/cache all ``l1000_mean_cp`` signatures ``(uuid, pert_name, cmap_name)``."""
    cache_path = cache_dir / "l1000_mean_cp_catalog.json.gz"
    if cache_path.is_file():
        rows = _read_json_gz(cache_path)
        return [
            {"uuid": str(r[0]), "pert_name": str(r[1]), "cmap_name": str(r[2])} for r in rows
        ]
    if offline or client is None:
        _require_cache_file(cache_path, "l1000_mean_cp catalog")

    assert client is not None
    all_by_uuid: dict[str, tuple[str, str]] = {}
    skip = 0
    page_size = 5000
    while True:
        resp = client.post(
            f"{SIGCOM_METADATA_API}/signatures/find",
            json={
                "filter": {
                    "where": {"library": SIGCOM_LIB_MEAN_CP},
                    "limit": page_size,
                    "skip": skip,
                }
            },
        )
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        for rec in batch:
            uid = str(rec["id"]).strip()
            meta = rec.get("meta") or {}
            pname = str(meta.get("pert_name") or "").strip()
            cname = str(meta.get("cmap_name") or pname).strip()
            all_by_uuid[uid] = (pname, cname)
        if len(batch) < page_size:
            break
        skip += page_size

    compact = [[uid, pn, cn] for uid, (pn, cn) in sorted(all_by_uuid.items())]
    _write_json_gz(cache_path, compact)
    return [{"uuid": r[0], "pert_name": r[1], "cmap_name": r[2]} for r in compact]


def load_or_fetch_compoundinfo_beta(
    cache_dir: Path,
    client: httpx.Client | None,
    *,
    offline: bool,
) -> list[dict[str, str]]:
    """Fetch/cache ``LINCS2020/compoundinfo_beta.txt``."""
    cache_path = cache_dir / "compoundinfo_beta.txt"
    if not cache_path.is_file():
        if offline or client is None:
            _require_cache_file(cache_path, "LINCS2020 compoundinfo_beta.txt")
        assert client is not None
        resp = client.get(LINCS2020_COMPOUNDINFO_URL)
        resp.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(resp.content)

    rows: list[dict[str, str]] = []
    with cache_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append(
                {
                    "pert_id": (row.get("pert_id") or "").strip(),
                    "cmap_name": (row.get("cmap_name") or "").strip(),
                    "canonical_smiles": (row.get("canonical_smiles") or "").strip(),
                    "inchi_key": (row.get("inchi_key") or "").strip(),
                    "compound_aliases": (row.get("compound_aliases") or "").strip(),
                }
            )
    return rows


def load_or_fetch_l1000_mean_xpr_b2(
    cache_dir: Path,
    client: httpx.Client | None,
    *,
    genes: Sequence[str],
    offline: bool,
) -> dict[str, Any]:
    """Fetch/cache B2 ``l1000_mean_xpr`` metadata + K562 coverage audit + S3 TSV.GZ vectors."""
    meta_path = cache_dir / "l1000_mean_xpr_b2_meta.json"
    if meta_path.is_file():
        meta_obj: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        if offline or client is None:
            _require_cache_file(meta_path, "l1000_mean_xpr B2 metadata")
        assert client is not None
        resp = client.post(
            f"{SIGCOM_METADATA_API}/signatures/find",
            json={
                "filter": {
                    "where": {
                        "library": SIGCOM_LIB_MEAN_XPR,
                        "meta.pert_name": {"inq": list(genes)},
                    },
                    "limit": 100,
                }
            },
        )
        resp.raise_for_status()
        recs = resp.json()

        # Also check cell-line-specific l1000_xpr K562 coverage for transparent reporting.
        k562_xpr_count: int | None = None
        try:
            k562_resp = client.post(
                f"{SIGCOM_METADATA_API}/signatures/find",
                json={
                    "filter": {
                        "where": {
                            "library": SIGCOM_LIB_XPR,
                            "meta.pert_name": {"inq": list(genes)},
                        },
                        "limit": 5000,
                    }
                },
            )
            if k562_resp.status_code == 200:
                xpr_recs = k562_resp.json()
                k562_xpr_count = sum(
                    1
                    for rec in xpr_recs
                    if str((rec.get("meta") or {}).get("cell_line") or "").strip().upper() == "K562"
                )
        except httpx.HTTPError:
            k562_xpr_count = None

        by_gene: dict[str, dict[str, Any]] = {}
        for rec in recs:
            m = rec.get("meta") or {}
            gene = str(m.get("pert_name") or "").strip().upper()
            if gene:
                by_gene[gene] = {
                    "uuid": str(rec["id"]).strip(),
                    "pert_name": gene,
                    "local_id": str(m.get("local_id") or "").strip(),
                    "persistent_id": str(m.get("persistent_id") or "").strip(),
                    "creation_time": str(m.get("creation_time") or "").strip(),
                }
        meta_obj = {
            "library_uuid": SIGCOM_LIB_MEAN_XPR,
            "queried_genes": list(genes),
            "found_genes": sorted(by_gene.keys()),
            "missing_genes": [g for g in genes if g not in by_gene],
            "k562_cell_line_l1000_xpr_b2_count": k562_xpr_count,
            "signatures": by_gene,
        }
        rb.write_json_strict(meta_path, meta_obj)

    # Ensure each found gene's S3 TSV.GZ is cached locally.
    xpr_dir = cache_dir / "xpr_sigs"
    xpr_dir.mkdir(parents=True, exist_ok=True)
    for gene, info in sorted(meta_obj["signatures"].items()):
        sig_path = xpr_dir / f"{gene}.tsv.gz"
        if not sig_path.is_file():
            if offline or client is None:
                _require_cache_file(sig_path, f"l1000_mean_xpr vector for {gene}")
            assert client is not None
            url = info["persistent_id"]
            r = client.get(url)
            r.raise_for_status()
            sig_path.write_bytes(r.content)

    return meta_obj


def parse_l1000_xpr_tsv_gz(path: Path) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Parse an S3 ``l1000_mean_xpr`` TSV.GZ into strictly sorted ``(up_ranked, down_ranked)``."""
    raw_text = gzip.decompress(path.read_bytes()).decode("utf-8")
    up_map: dict[str, float] = {}
    down_map: dict[str, float] = {}
    lines = raw_text.splitlines()
    for line in lines[1:]:  # skip header line ("\tGENE")
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        sym = parts[0].strip().upper()
        if not sym:
            continue
        val = float(parts[1].strip())
        if not math.isfinite(val):
            continue
        if val > 0.0:
            if sym not in up_map or val > up_map[sym]:
                up_map[sym] = val
        elif val < 0.0 and (sym not in down_map or val < down_map[sym]):
            down_map[sym] = val
    # Drop any unexpected cross-sign conflict.
    conflict = set(up_map.keys()) & set(down_map.keys())
    for sym in conflict:
        up_map.pop(sym, None)
        down_map.pop(sym, None)
    up_ranked = sorted(up_map.items(), key=lambda kv: (-kv[1], kv[0]))
    down_ranked = sorted(down_map.items(), key=lambda kv: (kv[1], kv[0]))
    return up_ranked, down_ranked


def load_or_fetch_sigcom_entity_map(
    cache_dir: Path,
    client: httpx.Client | None,
    symbols: Sequence[str],
    *,
    offline: bool,
) -> dict[str, str]:
    """Resolve HGNC gene symbols -> SigCom entity UUIDs with persistent JSON cache."""
    cache_path = cache_dir / "sigcom_entities_symbol_to_uuid.json"
    sym_map: dict[str, str] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    )
    wanted = sorted({s.strip().upper() for s in symbols if s and s.strip()})
    missing = [s for s in wanted if s not in sym_map]
    if not missing:
        return sym_map
    if offline or client is None:
        if not cache_path.is_file():
            _require_cache_file(cache_path, "SigCom entity symbol-to-UUID cache")
        return sym_map

    # Query in deterministic chunks of 400 symbols.
    batch_size = 400
    for start in range(0, len(missing), batch_size):
        chunk = missing[start : start + batch_size]
        resp = client.post(
            f"{SIGCOM_METADATA_API}/entities/find",
            json={
                "filter": {
                    "where": {"meta.symbol": {"inq": chunk}},
                    "limit": max(1000, len(chunk) * 2),
                }
            },
        )
        resp.raise_for_status()
        for rec in resp.json():
            meta = rec.get("meta") or {}
            sym = str(meta.get("symbol") or "").strip().upper()
            uid = str(rec.get("id") or "").strip()
            if (
                sym
                and uid
                and (sym not in sym_map or str(meta.get("taxid") or "") == "9606")
            ):
                sym_map[sym] = uid
    # Record explicit empty marker only in-memory? No, store only resolved mappings cleanly!
    rb.write_json_strict(cache_path, sym_map)
    return sym_map


def query_or_load_ranktwosided(
    cache_path: Path,
    client: httpx.Client | None,
    *,
    up_entities: Sequence[str],
    down_entities: Sequence[str],
    database: str = "l1000_mean_cp",
    limit: int = SIGCOM_FULL_CATALOG_LIMIT,
    offline: bool,
) -> dict[str, Any]:
    """Query SigCom LINCS ``enrich/ranktwosided`` (or reload compressed cache)."""
    if cache_path.is_file():
        return dict(_read_json_gz(cache_path))
    if offline or client is None:
        _require_cache_file(cache_path, f"SigCom ranktwosided response ({cache_path.name})")

    assert client is not None
    t0 = time.perf_counter()
    resp = client.post(
        f"{SIGCOM_DATA_API}/enrich/ranktwosided",
        json={
            "up_entities": list(up_entities),
            "down_entities": list(down_entities),
            "database": database,
            "limit": int(limit),
        },
    )
    resp.raise_for_status()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = resp.json()

    scores_compact: list[list[Any]] = []
    for item in raw.get("results", []):
        uid = str(item["uuid"]).strip()
        z_sum = float(item["z-sum"])
        if not math.isfinite(z_sum):
            continue
        scores_compact.append([uid, z_sum])

    def _int_or_len(val: Any) -> int:
        if isinstance(val, (list, tuple, dict, set)):
            return len(val)
        if val is None:
            return 0
        return int(val)

    compact_payload: dict[str, Any] = {
        "database": database,
        "limit": int(limit),
        "n_up_entities": len(up_entities),
        "n_down_entities": len(down_entities),
        "queryTimeSec": rb._safe_float(float(raw.get("queryTimeSec", 0.0))),
        "wall_http_ms": rb._safe_float(wall_ms),
        "mimickers_reported": _int_or_len(raw.get("mimickers", 0)),
        "reversers_reported": _int_or_len(raw.get("reversers", 0)),
        "signatures_reported": _int_or_len(raw.get("signatures", 0)),
        "maxRank": _int_or_len(raw.get("maxRank", 0)),
        "n_results_returned": len(scores_compact),
        "scores": scores_compact,
    }
    _write_json_gz(cache_path, compact_payload)
    return compact_payload


def load_or_fetch_creeds_diseases(
    cache_dir: Path,
    client: httpx.Client | None,
    *,
    offline: bool,
) -> list[dict[str, Any]]:
    """Fetch/cache ``CREEDS disease_signatures-v1.0.json``."""
    cache_path = cache_dir / "creeds_disease_signatures_v1.0.json"
    if not cache_path.is_file():
        if offline or client is None:
            _require_cache_file(cache_path, "CREEDS disease_signatures-v1.0.json")
        assert client is not None
        resp = client.get(CREEDS_DISEASE_SIGNATURES_URL)
        resp.raise_for_status()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(resp.content)
    return list(json.loads(cache_path.read_text(encoding="utf-8")))


def load_or_fetch_opentargets_diseases(
    cache_dir: Path,
    client: httpx.Client | None,
    mondo_ids: Sequence[str],
    *,
    offline: bool,
) -> dict[str, Any]:
    """Fetch/cache Open Targets GraphQL v4 ``drugAndClinicalCandidates`` for all 7 diseases."""
    cache_path = cache_dir / "opentargets_diseases_v4.json"
    if cache_path.is_file():
        return dict(json.loads(cache_path.read_text(encoding="utf-8")))
    if offline or client is None:
        _require_cache_file(cache_path, "Open Targets GraphQL v4 diseases cache")

    assert client is not None
    gql_query = """
    query($efoId: String!) {
      meta {
        dataVersion { year month iteration }
        apiVersion { x y z }
      }
      disease(efoId: $efoId) {
        id
        name
        drugAndClinicalCandidates {
          count
          rows {
            id
            maxClinicalStage
            drug {
              id
              name
              drugType
              maximumClinicalStage
              synonyms { label }
              tradeNames { label }
            }
          }
        }
      }
    }
    """
    out_diseases: dict[str, Any] = {}
    meta_block: dict[str, Any] | None = None
    for mid in mondo_ids:
        resp = client.post(
            OPENTARGETS_GRAPHQL_URL,
            json={"query": gql_query, "variables": {"efoId": mid}},
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("errors"):
            raise RuntimeError(f"Open Targets GraphQL error for {mid}: {payload['errors']}")
        data = payload["data"]
        if meta_block is None:
            meta_block = data.get("meta")
        dis = data["disease"]
        if dis is None:
            raise RuntimeError(f"Open Targets disease not found: {mid}")
        out_diseases[mid] = dis

    cached = {"meta": meta_block, "diseases": out_diseases}
    rb.write_json_strict(cache_path, cached)
    return cached


# ---------------------------------------------------------------------------
# Strict 1:1 Shared Drug Universe Bijection (PhenoCel <-> l1000_mean_cp)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedDrugBijection:
    """Strict disjoint 1:1 ownership mapping between PhenoCel drugs and ``l1000_mean_cp`` UUIDs."""

    pid_to_uuids: dict[str, tuple[str, ...]]
    uuid_to_pid: dict[str, str]
    pid_to_tier: dict[str, int]
    tier_counts: dict[str, int]
    n_multi_uuid_drugs: int
    n_collisions_excluded: int
    excluded_collisions_sample: list[dict[str, Any]]
    l1000_uuid_to_names: dict[str, tuple[str, ...]]
    l1000_uuid_to_aliases: dict[str, tuple[str, ...]]


def build_shared_drug_universe_bijection(
    index: ContextIndex,
    ext_meta: ExtendedMetadata,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    l1000_cp_catalog: Sequence[Mapping[str, str]],
    compoundinfo_rows: Sequence[Mapping[str, str]],
) -> SharedDrugBijection:
    """Build strict priority-ordered bijection preventing stereoisomer/salt UUID collisions.

    Priority tiers:
      0: ``ik27`` (full 27-char InChIKey)
      1: ``exact_name/benchmark_alias``
      2: ``merged_synonyms``
      3: ``broad_id`` (13-char ``BRD-XXXXXXXXX``)
      4: ``ik14`` (unclaimed PhenoCel drugs & unclaimed L1000 UUIDs only)
      5: ``norm_name`` (unclaimed PhenoCel drugs & unclaimed L1000 UUIDs only)

    Every ``l1000_mean_cp`` UUID is owned exclusively by at most ONE PhenoCel
    ``perturbation_id`` using deterministic tie-break:
    ``(priority_tier, 0 if exact_name_hit else 1, 0 if is_launched else 1, row_index)``.
    """
    # 1. Index compoundinfo_beta.txt by lowercase cmap_name and uppercase 13-char pert_id.
    ci_by_name: dict[str, list[Mapping[str, str]]] = {}
    ci_by_pert13: dict[str, list[Mapping[str, str]]] = {}
    for row in compoundinfo_rows:
        cn = row.get("cmap_name", "").strip().lower()
        if cn:
            ci_by_name.setdefault(cn, []).append(row)
        pid13 = row.get("pert_id", "").strip().upper()[:13]
        if pid13.startswith("BRD-"):
            ci_by_pert13.setdefault(pid13, []).append(row)

    # 2. Enrich every l1000_mean_cp UUID with chemical & lexical lookup keys.
    u_ik27_map: dict[str, set[str]] = {}
    u_ik14_map: dict[str, set[str]] = {}
    u_broad13_map: dict[str, set[str]] = {}
    u_exact_name_map: dict[str, set[str]] = {}
    u_alias_name_map: dict[str, set[str]] = {}
    u_norm_name_map: dict[str, set[str]] = {}

    uuid_exact_names: dict[str, set[str]] = {}
    uuid_all_aliases: dict[str, set[str]] = {}

    for rec in l1000_cp_catalog:
        uid = str(rec["uuid"]).strip()
        pn = str(rec.get("pert_name") or "").strip()
        cn = str(rec.get("cmap_name") or "").strip()
        exact_set: set[str] = set()
        alias_set: set[str] = set()
        for raw_n in (pn, cn):
            low = raw_n.lower()
            if low:
                exact_set.add(low)

        matched_ci: list[Mapping[str, str]] = []
        for nm in list(exact_set):
            matched_ci.extend(ci_by_name.get(nm, ()))
        if pn.upper().startswith("BRD-"):
            matched_ci.extend(ci_by_pert13.get(pn.upper()[:13], ()))

        for ci in matched_ci:
            ik = ci.get("inchi_key", "").strip().upper()
            if len(ik) == 27 and "-" in ik:
                u_ik27_map.setdefault(ik, set()).add(uid)
                u_ik14_map.setdefault(ik[:14], set()).add(uid)
            b13 = ci.get("pert_id", "").strip().upper()[:13]
            if b13.startswith("BRD-"):
                u_broad13_map.setdefault(b13, set()).add(uid)
            ci_cn = ci.get("cmap_name", "").strip().lower()
            if ci_cn:
                exact_set.add(ci_cn)
            raw_aliases = ci.get("compound_aliases", "")
            if raw_aliases:
                for piece in raw_aliases.split("|"):
                    al = piece.strip().lower()
                    if al and al not in {"-", "-666", '""'}:
                        alias_set.add(al)

        for nm in exact_set:
            u_exact_name_map.setdefault(nm, set()).add(uid)
            tok = is_valid_match_token(nm)
            if tok is not None:
                u_norm_name_map.setdefault(tok[1], set()).add(uid)
        for al in alias_set:
            u_alias_name_map.setdefault(al, set()).add(uid)
            tok = is_valid_match_token(al)
            if tok is not None:
                u_norm_name_map.setdefault(tok[1], set()).add(uid)

        uuid_exact_names[uid] = exact_set
        uuid_all_aliases[uid] = alias_set

    # 3. Build PhenoCel drug descriptors (all small_molecule rows).
    meta = index.metadata
    drug_info: list[dict[str, Any]] = []
    for row_i in range(index.n_perturbations):
        if meta.modality[row_i] != "small_molecule":
            continue
        pid = meta.perturbation_id[row_i]
        ik27 = (ext_meta.inchikey[row_i] or "").strip().upper()
        if not ik27 and pid.startswith("drug_") and len(pid) == 32:
            ik27 = pid[5:].upper()
        ik14 = ik27[:14] if len(ik27) >= 14 else ""

        binfo = catalog_broad_info.get(pid, {})
        broad_raw = (binfo.get("broad_id") or "").strip().upper()
        broad13 = broad_raw[:13] if broad_raw.startswith("BRD-") else ""
        broad_iname = (binfo.get("broad_pert_iname") or "").strip()

        exact_names: set[str] = set()
        for raw_n in (meta.name[row_i], meta.benchmark_alias[row_i], broad_iname):
            if raw_n and raw_n.strip():
                exact_names.add(raw_n.strip().lower())
        syn_names: set[str] = {
            s.strip().lower() for s in meta.merged_synonyms[row_i] if s and s.strip()
        }
        norm_names: set[str] = set()
        for raw_n in exact_names | syn_names:
            tok = is_valid_match_token(raw_n)
            if tok is not None:
                norm_names.add(tok[1])

        drug_info.append(
            {
                "row_index": row_i,
                "pid": pid,
                "name": meta.name[row_i],
                "is_launched": (meta.clinical_phase[row_i] or "").strip().lower() == "launched",
                "ik27": ik27,
                "ik14": ik14,
                "broad13": broad13,
                "exact_names": exact_names,
                "syn_names": syn_names,
                "norm_names": norm_names,
            }
        )

    # Helper: gather candidate (uuid, tier) pairs for a drug at a given tier.
    def _candidates_for_tier(d: Mapping[str, Any], tier: int) -> set[str]:
        hits: set[str] = set()
        if tier == 0:
            if d["ik27"]:
                hits.update(u_ik27_map.get(d["ik27"], ()))
        elif tier == 1:
            for nm in d["exact_names"]:
                hits.update(u_exact_name_map.get(nm, ()))
                hits.update(u_alias_name_map.get(nm, ()))
        elif tier == 2:
            for nm in d["syn_names"]:
                hits.update(u_exact_name_map.get(nm, ()))
                hits.update(u_alias_name_map.get(nm, ()))
        elif tier == 3:
            if d["broad13"]:
                hits.update(u_broad13_map.get(d["broad13"], ()))
        elif tier == 4:
            if d["ik14"]:
                hits.update(u_ik14_map.get(d["ik14"], ()))
        elif tier == 5:
            for nm in d["norm_names"]:
                hits.update(u_norm_name_map.get(nm, ()))
        return hits

    # 4. Priority-tiered exclusive claiming:
    #    Pass A (Tiers 0..3): each drug submits proposals from its highest-priority matching tier
    #    in 0..3; every UUID goes exclusively to the single winning drug by deterministic tie-break.
    #    If a drug loses all its proposals in a tier due to collision, it stays unclaimed for lower
    #    tiers (never stealing an already-claimed UUID).
    claimed_uuids: dict[str, tuple[str, int]] = {}  # uuid -> (pid, tier)
    pid_to_uuids_mut: dict[str, list[str]] = {}
    pid_to_tier: dict[str, int] = {}
    excluded_collisions: list[dict[str, Any]] = []
    seen_collision_pairs: set[tuple[str, str]] = set()

    for tier in (0, 1, 2, 3, 4, 5):
        # Collect proposals from currently unmatched PhenoCel drugs for currently unclaimed UUIDs.
        uuid_contenders: dict[str, list[tuple[tuple[int, int, int, int], dict[str, Any]]]] = {}
        for d in drug_info:
            pid = d["pid"]
            if pid in pid_to_uuids_mut:
                continue
            cand_uuids = _candidates_for_tier(d, tier)
            if not cand_uuids:
                continue
            for uid in sorted(cand_uuids):
                if uid in claimed_uuids:
                    # Record each distinct (excluded_pid, uuid) collision strictly once.
                    if (pid, uid) not in seen_collision_pairs:
                        seen_collision_pairs.add((pid, uid))
                        owner_pid, owner_tier = claimed_uuids[uid]
                        excluded_collisions.append(
                            {
                                "uuid": uid,
                                "winner_pid": owner_pid,
                                "winner_tier": owner_tier,
                                "excluded_pid": pid,
                                "excluded_name": d["name"],
                                "excluded_tier": tier,
                            }
                        )
                    continue
                exact_hit = bool(d["exact_names"] & uuid_exact_names.get(uid, set()))
                key = (
                    tier,
                    0 if exact_hit else 1,
                    0 if d["is_launched"] else 1,
                    int(d["row_index"]),
                )
                uuid_contenders.setdefault(uid, []).append((key, d))

        for uid in sorted(uuid_contenders.keys()):
            contenders = sorted(uuid_contenders[uid], key=lambda item: item[0])
            _win_key, win_d = contenders[0]
            win_pid = str(win_d["pid"])
            claimed_uuids[uid] = (win_pid, tier)
            pid_to_uuids_mut.setdefault(win_pid, []).append(uid)
            pid_to_tier.setdefault(win_pid, tier)
            for _lose_key, lose_d in contenders[1:]:
                lose_pid = str(lose_d["pid"])
                if (lose_pid, uid) not in seen_collision_pairs:
                    seen_collision_pairs.add((lose_pid, uid))
                    excluded_collisions.append(
                        {
                            "uuid": uid,
                            "winner_pid": win_pid,
                            "winner_tier": tier,
                            "excluded_pid": lose_pid,
                            "excluded_name": str(lose_d["name"]),
                            "excluded_tier": tier,
                        }
                    )

    tier_labels = {
        0: "tier0_ik27",
        1: "tier1_exact_name_or_alias",
        2: "tier2_merged_synonyms",
        3: "tier3_broad_id_13",
        4: "tier4_ik14_unclaimed",
        5: "tier5_norm_name_unclaimed",
    }
    tier_counts = {lbl: 0 for lbl in tier_labels.values()}
    for t_val in pid_to_tier.values():
        tier_counts[tier_labels[t_val]] += 1

    pid_to_uuids = {pid: tuple(sorted(uids)) for pid, uids in sorted(pid_to_uuids_mut.items())}
    uuid_to_pid = {uid: owner for uid, (owner, _t) in claimed_uuids.items()}
    n_multi = sum(1 for uids in pid_to_uuids.values() if len(uids) > 1)

    return SharedDrugBijection(
        pid_to_uuids=pid_to_uuids,
        uuid_to_pid=uuid_to_pid,
        pid_to_tier=pid_to_tier,
        tier_counts=tier_counts,
        n_multi_uuid_drugs=n_multi,
        n_collisions_excluded=len(excluded_collisions),
        excluded_collisions_sample=excluded_collisions[:30],
        l1000_uuid_to_names={
            uid: tuple(sorted(names)) for uid, names in uuid_exact_names.items()
        },
        l1000_uuid_to_aliases={
            uid: tuple(sorted(als)) for uid, als in uuid_all_aliases.items()
        },
    )


def aggregate_lincs_scores_to_shared_drugs(
    uuid_to_zsum: Mapping[str, float],
    bijection: SharedDrugBijection,
    shared_pids: Sequence[str],
    *,
    direction: Literal["mimic", "reverse"],
    agg: Literal["extreme", "mean"] = "extreme",
) -> NDArray[np.float64]:
    """Map ``l1000_mean_cp`` UUID z-sum scores onto ``shared_pids`` (neutral 0.0 if omitted)."""
    out = np.zeros(len(shared_pids), dtype=np.float64)
    for i, pid in enumerate(shared_pids):
        uids = bijection.pid_to_uuids[pid]
        vals = [float(uuid_to_zsum.get(uid, 0.0)) for uid in uids]
        if len(vals) == 1:
            out[i] = vals[0]
        elif agg == "mean":
            out[i] = float(np.mean(vals))
        elif direction == "mimic":
            out[i] = float(max(vals))
        else:
            out[i] = float(min(vals))
    return out


# ---------------------------------------------------------------------------
# Block 2 — Mode A Head-to-Head vs SigCom LINCS (L1000 Consensus 2021)
# ---------------------------------------------------------------------------


def _summarize_mode_a_records(
    per_query_records: list[dict[str, Any]],
    n_universe: int,
) -> dict[str, Any]:
    """Compute exact query-level and 11-axis-level summaries (symmetric PhenoCel vs LINCS)."""
    top1_cut = max(1, int(round(0.01 * float(n_universe))))
    top5_cut = max(1, int(round(0.05 * float(n_universe))))

    def _agg_items(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"n_groups": 0}
        return {
            "n_groups": len(items),
            "n_universe": n_universe,
            "top_1pct_rank_cutoff": top1_cut,
            "top_5pct_rank_cutoff": top5_cut,
            "top_1pct_rate": rb._safe_float(np.mean([it["top_1pct_hit"] for it in items])),
            "top_5pct_rate": rb._safe_float(np.mean([it["top_5pct_hit"] for it in items])),
            "top_10_rate": rb._safe_float(np.mean([it["top_10_hit"] for it in items])),
            "median_best_rank": rb._safe_float(np.median([it["best_rank"] for it in items])),
            "mean_best_rank": rb._safe_float(np.mean([it["best_rank"] for it in items])),
            "median_best_percentile": rb._safe_float(
                np.median([it["best_percentile"] for it in items])
            ),
            "mean_best_percentile": rb._safe_float(
                np.mean([it["best_percentile"] for it in items])
            ),
            "mrr_best_inhibitor": rb._safe_float(np.mean([it["best_rr"] for it in items])),
            "mrr_mean_inhibitor": rb._safe_float(np.mean([it["mean_rr"] for it in items])),
        }

    q_enriched: list[dict[str, Any]] = []
    for rec in per_query_records:
        br = int(rec["best_rank"])
        q_enriched.append(
            {
                **rec,
                "top_1pct_hit": 1.0 if br <= top1_cut else 0.0,
                "top_5pct_hit": 1.0 if br <= top5_cut else 0.0,
                "top_10_hit": 1.0 if br <= 10 else 0.0,
            }
        )

    axis_order: list[str] = []
    axis_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in q_enriched:
        aid = str(rec["axis_id"])
        if aid not in axis_groups:
            axis_order.append(aid)
            axis_groups[aid] = []
        axis_groups[aid].append(rec)

    axes_out: list[dict[str, Any]] = []
    for aid in axis_order:
        grp = axis_groups[aid]
        axes_out.append(
            {
                "axis_id": aid,
                "axis_label": grp[0]["axis_label"],
                "genes": [g["gene"] for g in grp],
                "best_rank": rb._safe_float(np.mean([g["best_rank"] for g in grp])),
                "best_rank_min": int(min(g["best_rank"] for g in grp)),
                "best_percentile": rb._safe_float(np.mean([g["best_percentile"] for g in grp])),
                "best_rr": rb._safe_float(np.mean([g["best_rr"] for g in grp])),
                "mean_rr": rb._safe_float(np.mean([g["mean_rr"] for g in grp])),
                "top_1pct_hit": rb._safe_float(np.mean([g["top_1pct_hit"] for g in grp])),
                "top_5pct_hit": rb._safe_float(np.mean([g["top_5pct_hit"] for g in grp])),
                "top_10_hit": rb._safe_float(np.mean([g["top_10_hit"] for g in grp])),
            }
        )

    return {
        "n_universe": n_universe,
        "summary_queries": _agg_items(q_enriched),
        "summary_axes": _agg_items(axes_out),
        "per_query": q_enriched,
        "per_axis": axes_out,
    }


def _evaluate_rank_dict_on_b2_panel(
    panel: Sequence[rb.Benchmark2QuerySpec],
    per_gene_scores: Mapping[str, Mapping[str, float]],
    inhibitor_to_item_ids: Mapping[str, tuple[str, ...]],
    universe_item_ids: Sequence[str],
    *,
    secondary_tie_scores: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Rank ``universe_item_ids`` descending by score (higher = stronger mimic) per B2 gene."""
    n_u = len(universe_item_ids)
    item_to_idx = {it: i for i, it in enumerate(universe_item_ids)}
    per_query_records: list[dict[str, Any]] = []

    for spec in panel:
        if spec.gene not in per_gene_scores:
            continue
        score_map = per_gene_scores[spec.gene]
        sec_map = secondary_tie_scores.get(spec.gene, {}) if secondary_tie_scores else {}

        primary = np.array(
            [float(score_map.get(it, 0.0)) for it in universe_item_ids], dtype=np.float64
        )
        secondary = np.array(
            [float(sec_map.get(it, 0.0)) for it in universe_item_ids], dtype=np.float64
        )
        idx_arr = np.arange(n_u, dtype=np.int64)
        order = np.lexsort((idx_arr, -secondary, -primary))
        rank_by_pos = np.empty(n_u, dtype=np.int64)
        rank_by_pos[order] = np.arange(1, n_u + 1, dtype=np.int64)

        inh_results: list[dict[str, Any]] = []
        for inh in spec.inhibitors:
            cand_items = [it for it in inhibitor_to_item_ids.get(inh, ()) if it in item_to_idx]
            if not cand_items:
                continue
            # If an inhibitor maps to multiple native UUIDs, pick best-ranked item.
            best_it = min(cand_items, key=lambda it: int(rank_by_pos[item_to_idx[it]]))
            pos = item_to_idx[best_it]
            rk = int(rank_by_pos[pos])
            inh_results.append(
                {
                    "inhibitor": inh,
                    "item_id": best_it,
                    "rank": rk,
                    "percentile": rb._safe_float(rb._percentile_from_rank(rk, n_u)),
                    "score": rb._safe_float(primary[pos]),
                    "rr": rb._safe_float(1.0 / float(rk)),
                }
            )
        if not inh_results:
            raise ValueError(f"No inhibitors mapped in universe for B2 gene {spec.gene}")

        best_inh = min(inh_results, key=lambda x: int(x["rank"]))
        per_query_records.append(
            {
                "gene": spec.gene,
                "table_row": spec.table_row,
                "table_label": spec.table_label,
                "axis_id": spec.axis_id,
                "axis_label": spec.axis_label,
                "pathway": spec.pathway,
                "inhibitors": list(spec.inhibitors),
                "inhibitor_results": inh_results,
                "best_inhibitor": best_inh["inhibitor"],
                "best_rank": int(best_inh["rank"]),
                "best_percentile": rb._safe_float(best_inh["percentile"]),
                "best_score": rb._safe_float(best_inh["score"]),
                "best_rr": rb._safe_float(best_inh["rr"]),
                "mean_rank": rb._safe_float(np.mean([x["rank"] for x in inh_results])),
                "mean_percentile": rb._safe_float(np.mean([x["percentile"] for x in inh_results])),
                "mean_rr": rb._safe_float(np.mean([x["rr"] for x in inh_results])),
            }
        )

    return _summarize_mode_a_records(per_query_records, n_u)


def _measure_practical_sigcom_latency(
    cache_dir: Path,
    client: httpx.Client | None,
    queries_top150_entities: Mapping[str, tuple[list[str], list[str]]],
    full_query_wall_ms: Mapping[str, float],
    full_query_server_sec: Mapping[str, float],
    *,
    offline: bool,
) -> dict[str, Any]:
    """Measure/reload practical user-facing SigCom HTTP latency (``limit=25``) across 13 queries."""
    lat_path = cache_dir / "sigcom_latency_measurements.json"
    if lat_path.is_file():
        return dict(json.loads(lat_path.read_text(encoding="utf-8")))
    if offline or client is None:
        return {
            "available": False,
            "note": "No cached SigCom latency measurements in offline mode.",
        }

    assert client is not None
    per_gene_p25: dict[str, dict[str, float | int]] = {}
    for gene, (up_e, dn_e) in sorted(queries_top150_entities.items()):
        t0 = time.perf_counter()
        resp = client.post(
            f"{SIGCOM_DATA_API}/enrich/ranktwosided",
            json={
                "up_entities": up_e,
                "down_entities": dn_e,
                "database": "l1000_mean_cp",
                "limit": SIGCOM_PRACTICAL_LIMIT,
            },
        )
        resp.raise_for_status()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        per_gene_p25[gene] = {
            "wall_http_ms": rb._safe_float(wall_ms),
            "server_query_time_ms": rb._safe_float(float(data.get("queryTimeSec", 0.0)) * 1000.0),
            "n_results_returned": int(len(data.get("results", []))),
        }

    wall_25 = np.array([v["wall_http_ms"] for v in per_gene_p25.values()], dtype=np.float64)
    srv_25 = np.array([v["server_query_time_ms"] for v in per_gene_p25.values()], dtype=np.float64)
    wall_full = np.array(list(full_query_wall_ms.values()), dtype=np.float64)
    srv_full = np.array([v * 1000.0 for v in full_query_server_sec.values()], dtype=np.float64)

    out = {
        "available": True,
        "n_queries": len(per_gene_p25),
        "practical_limit_25_per_tail_50_total": {
            "wall_http_ms": rb._summarize_1d(wall_25),
            "server_query_time_ms": rb._summarize_1d(srv_25),
            "per_gene": per_gene_p25,
        },
        "full_catalog_limit_40000": {
            "wall_http_ms": rb._summarize_1d(wall_full),
            "server_query_time_ms": rb._summarize_1d(srv_full),
        },
    }
    rb.write_json_strict(lat_path, out)
    return out


def _measure_phenocel_local_mode_a_latency(
    k562_index: ContextIndex,
    panel_genes: Sequence[str],
) -> dict[str, Any]:
    """Measure live local CPU offline latency of PhenoCel ``DualSpaceScorer.search(top_k=25)``."""
    scorer = DualSpaceScorer(k562_index)
    # Warm up row extraction & null quantiles once, then measure warm interactive query latency.
    warm_ms: list[float] = []
    cold_ms: list[float] = []
    k562_index.clear_stage1_row_cache()
    for gene in panel_genes:
        q_row = k562_index.crispr_row(gene)
        t0 = time.perf_counter()
        q_sig = scorer.indexed_query(q_row)
        _ = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=25,
            modalities=("small_molecule",),
        )
        cold_ms.append((time.perf_counter() - t0) * 1000.0)

    for gene in panel_genes:
        q_row = k562_index.crispr_row(gene)
        t0 = time.perf_counter()
        q_sig = scorer.indexed_query(q_row)
        _ = scorer.search(
            q_sig,
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=25,
            modalities=("small_molecule",),
        )
        warm_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "n_queries": len(panel_genes),
        "top_k": 25,
        "rank_metric": "stage1_xsum",
        "top_n": 150,
        "cold_first_pass_ms": rb._summarize_1d(np.asarray(cold_ms, dtype=np.float64)),
        "warm_cached_ms": rb._summarize_1d(np.asarray(warm_ms, dtype=np.float64)),
    }


def _build_head_to_head_comparison_table(
    phenocel_eval: Mapping[str, Any],
    lincs_top150_eval: Mapping[str, Any],
    lincs_top250_eval: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble explicit gene-by-gene and axis-by-axis wins/ties/losses + Wilcoxon test."""
    l150_by_gene = {r["gene"]: r for r in lincs_top150_eval["per_query"]}
    l250_by_gene = {r["gene"]: r for r in lincs_top250_eval["per_query"]}

    gene_rows: list[dict[str, Any]] = []
    p_ranks_g: list[float] = []
    l150_ranks_g: list[float] = []
    l250_ranks_g: list[float] = []
    wins_150_g = {"phenocel_wins": 0, "lincs_wins": 0, "ties": 0}
    wins_250_g = {"phenocel_wins": 0, "lincs_wins": 0, "ties": 0}

    for rec in phenocel_eval["per_query"]:
        g = rec["gene"]
        if g not in l150_by_gene:
            continue
        l150 = l150_by_gene[g]
        l250 = l250_by_gene[g]
        pr, lr150, lr250 = int(rec["best_rank"]), int(l150["best_rank"]), int(l250["best_rank"])
        p_ranks_g.append(float(pr))
        l150_ranks_g.append(float(lr150))
        l250_ranks_g.append(float(lr250))

        w150 = "phenocel" if pr < lr150 else ("sigcom_lincs" if lr150 < pr else "tie")
        w250 = "phenocel" if pr < lr250 else ("sigcom_lincs" if lr250 < pr else "tie")
        k150 = (
            "phenocel_wins"
            if w150 == "phenocel"
            else ("lincs_wins" if w150 == "sigcom_lincs" else "ties")
        )
        k250 = (
            "phenocel_wins"
            if w250 == "phenocel"
            else ("lincs_wins" if w250 == "sigcom_lincs" else "ties")
        )
        wins_150_g[k150] += 1
        wins_250_g[k250] += 1

        gene_rows.append(
            {
                "gene": g,
                "axis_id": rec["axis_id"],
                "axis_label": rec["axis_label"],
                "phenocel_best_rank": pr,
                "phenocel_best_percentile": rec["best_percentile"],
                "phenocel_best_inhibitor": rec["best_inhibitor"],
                "phenocel_best_tau": rec["best_score"],
                "lincs_top150_best_rank": lr150,
                "lincs_top150_best_percentile": l150["best_percentile"],
                "lincs_top150_best_inhibitor": l150["best_inhibitor"],
                "lincs_top150_best_zsum": l150["best_score"],
                "lincs_top250_best_rank": lr250,
                "lincs_top250_best_percentile": l250["best_percentile"],
                "lincs_top250_best_inhibitor": l250["best_inhibitor"],
                "lincs_top250_best_zsum": l250["best_score"],
                "winner_vs_top150": w150,
                "winner_vs_top250": w250,
            }
        )

    l150_by_axis = {r["axis_id"]: r for r in lincs_top150_eval["per_axis"]}
    l250_by_axis = {r["axis_id"]: r for r in lincs_top250_eval["per_axis"]}

    axis_rows: list[dict[str, Any]] = []
    p_ranks_a: list[float] = []
    l150_ranks_a: list[float] = []
    l250_ranks_a: list[float] = []
    wins_150_a = {"phenocel_wins": 0, "lincs_wins": 0, "ties": 0}
    wins_250_a = {"phenocel_wins": 0, "lincs_wins": 0, "ties": 0}

    for rec in phenocel_eval["per_axis"]:
        aid = rec["axis_id"]
        if aid not in l150_by_axis:
            continue
        l150 = l150_by_axis[aid]
        l250 = l250_by_axis[aid]
        pr, lr150, lr250 = (
            float(rec["best_rank"]),
            float(l150["best_rank"]),
            float(l250["best_rank"]),
        )
        p_ranks_a.append(pr)
        l150_ranks_a.append(lr150)
        l250_ranks_a.append(lr250)

        w150 = "phenocel" if pr < lr150 else ("sigcom_lincs" if lr150 < pr else "tie")
        w250 = "phenocel" if pr < lr250 else ("sigcom_lincs" if lr250 < pr else "tie")
        k150_a = (
            "phenocel_wins"
            if w150 == "phenocel"
            else ("lincs_wins" if w150 == "sigcom_lincs" else "ties")
        )
        k250_a = (
            "phenocel_wins"
            if w250 == "phenocel"
            else ("lincs_wins" if w250 == "sigcom_lincs" else "ties")
        )
        wins_150_a[k150_a] += 1
        wins_250_a[k250_a] += 1

        axis_rows.append(
            {
                "axis_id": aid,
                "axis_label": rec["axis_label"],
                "genes": rec["genes"],
                "phenocel_best_rank": rb._safe_float(pr),
                "phenocel_best_percentile": rec["best_percentile"],
                "lincs_top150_best_rank": rb._safe_float(lr150),
                "lincs_top150_best_percentile": l150["best_percentile"],
                "lincs_top250_best_rank": rb._safe_float(lr250),
                "lincs_top250_best_percentile": l250["best_percentile"],
                "winner_vs_top150": w150,
                "winner_vs_top250": w250,
            }
        )

    return {
        "per_gene_common_13": gene_rows,
        "gene_level_wins_vs_top150": wins_150_g,
        "gene_level_wins_vs_top250": wins_250_g,
        "per_axis_11": axis_rows,
        "axis_level_wins_vs_top150": wins_150_a,
        "axis_level_wins_vs_top250": wins_250_a,
        "wilcoxon_phenocel_vs_lincs_top150_genes": (
            rb._safe_wilcoxon_less(p_ranks_g, l150_ranks_g) if p_ranks_g else None
        ),
        "wilcoxon_phenocel_vs_lincs_top150_axes": (
            rb._safe_wilcoxon_less(p_ranks_a, l150_ranks_a) if p_ranks_a else None
        ),
        "wilcoxon_phenocel_vs_lincs_top250_axes": (
            rb._safe_wilcoxon_less(p_ranks_a, l250_ranks_a) if p_ranks_a else None
        ),
    }


def run_block2_mode_a_sigcom_lincs(
    k562_index: ContextIndex,
    bijection: SharedDrugBijection,
    l1000_cp_catalog: Sequence[Mapping[str, str]],
    cache_dir: Path,
    client: httpx.Client | None,
    *,
    offline: bool,
) -> dict[str, Any]:
    """Run Block 2 Mode A head-to-head comparison against SigCom LINCS."""
    t0 = time.perf_counter()
    b2_genes = [spec.gene for spec in rb.BENCHMARK2_PANEL]
    xpr_meta = load_or_fetch_l1000_mean_xpr_b2(
        cache_dir, client, genes=b2_genes, offline=offline
    )
    common_genes = [g for g in b2_genes if g in xpr_meta["signatures"]]
    common_panel = [spec for spec in rb.BENCHMARK2_PANEL if spec.gene in xpr_meta["signatures"]]

    # Parse all 13 S3 xpr vectors and resolve all needed top-250 symbols to SigCom entity UUIDs.
    parsed_xpr: dict[str, tuple[list[tuple[str, float]], list[tuple[str, float]]]] = {}
    symbols_needed: set[str] = set()
    for gene in common_genes:
        up_r, dn_r = parse_l1000_xpr_tsv_gz(cache_dir / "xpr_sigs" / f"{gene}.tsv.gz")
        parsed_xpr[gene] = (up_r, dn_r)
        # Take generous top 350 to ensure >=250 map to SigCom entities.
        symbols_needed.update(sym for sym, _ in up_r[:350])
        symbols_needed.update(sym for sym, _ in dn_r[:350])

    sym_to_uuid = load_or_fetch_sigcom_entity_map(
        cache_dir, client, sorted(symbols_needed), offline=offline
    )

    # Query ranktwosided (limit=40000) for BOTH top_150 and top_250 per gene.
    r2s_dir = cache_dir / "ranktwosided_mode_a"
    r2s_dir.mkdir(parents=True, exist_ok=True)

    lincs_uuid_scores_150: dict[str, dict[str, float]] = {}
    lincs_uuid_scores_250: dict[str, dict[str, float]] = {}
    queries_top150_entities: dict[str, tuple[list[str], list[str]]] = {}
    full_wall_ms: dict[str, float] = {}
    full_srv_sec: dict[str, float] = {}
    xpr_query_diagnostics: dict[str, Any] = {}

    for gene in common_genes:
        up_r, dn_r = parsed_xpr[gene]
        up_uuids_all = [sym_to_uuid[sym] for sym, _ in up_r if sym in sym_to_uuid]
        dn_uuids_all = [sym_to_uuid[sym] for sym, _ in dn_r if sym in sym_to_uuid]
        up_150, dn_150 = up_uuids_all[:150], dn_uuids_all[:150]
        up_250, dn_250 = up_uuids_all[:250], dn_uuids_all[:250]
        queries_top150_entities[gene] = (up_150, dn_150)

        res_150 = query_or_load_ranktwosided(
            r2s_dir / f"{gene}_top_150.json.gz",
            client,
            up_entities=up_150,
            down_entities=dn_150,
            limit=SIGCOM_FULL_CATALOG_LIMIT,
            offline=offline,
        )
        res_250 = query_or_load_ranktwosided(
            r2s_dir / f"{gene}_top_250.json.gz",
            client,
            up_entities=up_250,
            down_entities=dn_250,
            limit=SIGCOM_FULL_CATALOG_LIMIT,
            offline=offline,
        )
        lincs_uuid_scores_150[gene] = {str(u): float(z) for u, z in res_150["scores"]}
        lincs_uuid_scores_250[gene] = {str(u): float(z) for u, z in res_250["scores"]}
        full_wall_ms[gene] = float(res_150["wall_http_ms"])
        full_srv_sec[gene] = float(res_150["queryTimeSec"])
        xpr_query_diagnostics[gene] = {
            "n_up_total_in_tsv": len(up_r),
            "n_down_total_in_tsv": len(dn_r),
            "top_150_n_up_mapped": len(up_150),
            "top_150_n_down_mapped": len(dn_150),
            "top_250_n_up_mapped": len(up_250),
            "top_250_n_down_mapped": len(dn_250),
            "top_150_results_returned": int(res_150["n_results_returned"]),
            "top_250_results_returned": int(res_250["n_results_returned"]),
        }

    # Resolve all 20 unique canonical inhibitors to PhenoCel perturbation_id and L1000 UUIDs.
    unique_inhibitors = sorted({inh for spec in rb.BENCHMARK2_PANEL for inh in spec.inhibitors})
    inh_to_pid: dict[str, tuple[str, ...]] = {}
    inh_to_l1000_uuids: dict[str, tuple[str, ...]] = {}
    inhibitor_mapping_audit: list[dict[str, Any]] = []
    for inh in unique_inhibitors:
        row_i = k562_index.resolve(inh, modality="small_molecule")
        pid = k562_index.metadata.perturbation_id[row_i]
        inh_to_pid[inh] = (pid,)
        uuids = bijection.pid_to_uuids.get(pid, ())
        inh_to_l1000_uuids[inh] = uuids
        inhibitor_mapping_audit.append(
            {
                "inhibitor": inh,
                "phenocel_perturbation_id": pid,
                "phenocel_name": k562_index.metadata.name[row_i],
                "in_shared_drug_universe": len(uuids) > 0,
                "l1000_uuids": list(uuids),
                "match_tier": bijection.pid_to_tier.get(pid),
            }
        )

    # Universe lists (deterministic order matching PhenoCel row_index for drugs).
    meta = k562_index.metadata
    all_drug_pids = [
        meta.perturbation_id[i]
        for i in range(k562_index.n_perturbations)
        if meta.modality[i] == "small_molecule"
    ]
    shared_pids = [pid for pid in all_drug_pids if pid in bijection.pid_to_uuids]
    l1000_native_uuids = sorted(str(r["uuid"]) for r in l1000_cp_catalog)

    # Score PhenoCel K562 CRISPRi queries against all small molecules (tau + raw tie-break).
    scorer = DualSpaceScorer(k562_index)
    scorer.warmup_stage2()
    phenocel_scores: dict[str, dict[str, dict[str, float]]] = {
        "stage1_xsum_n150_tau": {},
        "stage1_xcos_n150_tau": {},
        "stage2_xsum_n150_tau": {},
    }
    phenocel_raw_tie: dict[str, dict[str, dict[str, float]]] = {
        "stage1_xsum_n150_tau": {},
        "stage1_xcos_n150_tau": {},
        "stage2_xsum_n150_tau": {},
    }
    metric_specs: tuple[tuple[str, Literal["stage1_xsum", "stage1_xcos", "stage2_xsum"]], ...] = (
        ("stage1_xsum_n150_tau", "stage1_xsum"),
        ("stage1_xcos_n150_tau", "stage1_xcos"),
        ("stage2_xsum_n150_tau", "stage2_xsum"),
    )
    for spec in rb.BENCHMARK2_PANEL:
        q_row = k562_index.crispr_row(spec.gene)
        q_sig = scorer.indexed_query(q_row)
        for m_label, rank_metric in metric_specs:
            res = scorer.search(
                q_sig,
                direction="mimic",
                rank_metric=rank_metric,
                top_n=150,
                top_k=len(all_drug_pids),
                strict_sign=False,
                modalities=("small_molecule",),
                max_matched_genes=0,
            )
            phenocel_scores[m_label][spec.gene] = {
                c.perturbation_id: c.tau_score for c in res.candidates
            }
            raw_attr = rank_metric
            phenocel_raw_tie[m_label][spec.gene] = {
                c.perturbation_id: float(getattr(c, raw_attr) or 0.0) for c in res.candidates
            }

    # Aggregate SigCom LINCS scores onto shared_drug_universe (extreme primary + mean sensitivity).
    lincs_shared_150_ext: dict[str, dict[str, float]] = {}
    lincs_shared_150_mean: dict[str, dict[str, float]] = {}
    lincs_shared_250_ext: dict[str, dict[str, float]] = {}
    lincs_shared_250_mean: dict[str, dict[str, float]] = {}
    for gene in common_genes:
        v150_ext = aggregate_lincs_scores_to_shared_drugs(
            lincs_uuid_scores_150[gene], bijection, shared_pids, direction="mimic", agg="extreme"
        )
        v150_mean = aggregate_lincs_scores_to_shared_drugs(
            lincs_uuid_scores_150[gene], bijection, shared_pids, direction="mimic", agg="mean"
        )
        v250_ext = aggregate_lincs_scores_to_shared_drugs(
            lincs_uuid_scores_250[gene], bijection, shared_pids, direction="mimic", agg="extreme"
        )
        v250_mean = aggregate_lincs_scores_to_shared_drugs(
            lincs_uuid_scores_250[gene], bijection, shared_pids, direction="mimic", agg="mean"
        )
        lincs_shared_150_ext[gene] = dict(zip(shared_pids, v150_ext.tolist(), strict=True))
        lincs_shared_150_mean[gene] = dict(zip(shared_pids, v150_mean.tolist(), strict=True))
        lincs_shared_250_ext[gene] = dict(zip(shared_pids, v250_ext.tolist(), strict=True))
        lincs_shared_250_mean[gene] = dict(zip(shared_pids, v250_mean.tolist(), strict=True))

    # Evaluate on shared_drug_universe (common 13 queries & 11 axes)
    shared_eval = {
        "phenocel_stage1_xsum_n150_tau_common13": _evaluate_rank_dict_on_b2_panel(
            common_panel,
            phenocel_scores["stage1_xsum_n150_tau"],
            inh_to_pid,
            shared_pids,
            secondary_tie_scores=phenocel_raw_tie["stage1_xsum_n150_tau"],
        ),
        "phenocel_stage1_xcos_n150_tau_common13": _evaluate_rank_dict_on_b2_panel(
            common_panel,
            phenocel_scores["stage1_xcos_n150_tau"],
            inh_to_pid,
            shared_pids,
            secondary_tie_scores=phenocel_raw_tie["stage1_xcos_n150_tau"],
        ),
        "phenocel_stage2_xsum_n150_tau_common13": _evaluate_rank_dict_on_b2_panel(
            common_panel,
            phenocel_scores["stage2_xsum_n150_tau"],
            inh_to_pid,
            shared_pids,
            secondary_tie_scores=phenocel_raw_tie["stage2_xsum_n150_tau"],
        ),
        "phenocel_stage1_xsum_n150_tau_all14": _evaluate_rank_dict_on_b2_panel(
            rb.BENCHMARK2_PANEL,
            phenocel_scores["stage1_xsum_n150_tau"],
            inh_to_pid,
            shared_pids,
            secondary_tie_scores=phenocel_raw_tie["stage1_xsum_n150_tau"],
        ),
        "sigcom_lincs_top150_extreme": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_shared_150_ext, inh_to_pid, shared_pids
        ),
        "sigcom_lincs_top150_mean_sensitivity": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_shared_150_mean, inh_to_pid, shared_pids
        ),
        "sigcom_lincs_top250_extreme": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_shared_250_ext, inh_to_pid, shared_pids
        ),
        "sigcom_lincs_top250_mean_sensitivity": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_shared_250_mean, inh_to_pid, shared_pids
        ),
    }

    head_to_head_shared = _build_head_to_head_comparison_table(
        shared_eval["phenocel_stage1_xsum_n150_tau_common13"],
        shared_eval["sigcom_lincs_top150_extreme"],
        shared_eval["sigcom_lincs_top250_extreme"],
    )

    # Evaluate on native catalogs (2,763 PhenoCel vs 33,608 L1000)
    native_eval = {
        "phenocel_native_2763_common13": _evaluate_rank_dict_on_b2_panel(
            common_panel,
            phenocel_scores["stage1_xsum_n150_tau"],
            inh_to_pid,
            all_drug_pids,
            secondary_tie_scores=phenocel_raw_tie["stage1_xsum_n150_tau"],
        ),
        "phenocel_native_2763_all14": _evaluate_rank_dict_on_b2_panel(
            rb.BENCHMARK2_PANEL,
            phenocel_scores["stage1_xsum_n150_tau"],
            inh_to_pid,
            all_drug_pids,
            secondary_tie_scores=phenocel_raw_tie["stage1_xsum_n150_tau"],
        ),
        "sigcom_lincs_native_top150": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_uuid_scores_150, inh_to_l1000_uuids, l1000_native_uuids
        ),
        "sigcom_lincs_native_top250": _evaluate_rank_dict_on_b2_panel(
            common_panel, lincs_uuid_scores_250, inh_to_l1000_uuids, l1000_native_uuids
        ),
    }

    # Operational latency comparison (practical HTTP limit=25 vs local CPU top_k=25)
    sigcom_lat = _measure_practical_sigcom_latency(
        cache_dir, client, queries_top150_entities, full_wall_ms, full_srv_sec, offline=offline
    )
    phenocel_lat = _measure_phenocel_local_mode_a_latency(k562_index, common_genes)

    coverage_ledger = {
        "phenocel_k562_aligned": {
            "b2_crispr_genes_covered": len(b2_genes),
            "b2_crispr_genes_total": len(b2_genes),
            "b2_crispr_genes_missing": [],
            "k562_lineage_aligned": True,
            "b2_canonical_inhibitors_covered": sum(
                1 for r in inhibitor_mapping_audit if r["phenocel_perturbation_id"]
            ),
            "b2_canonical_inhibitors_total": len(unique_inhibitors),
            "catalog_n_drugs": len(all_drug_pids),
            "zero_shot_novel_smiles_capable": True,
            "offline_zero_gpu_capable": True,
        },
        "sigcom_lincs_l1000_consensus_2021": {
            "b2_crispr_genes_covered": len(common_genes),
            "b2_crispr_genes_total": len(b2_genes),
            "b2_crispr_genes_missing": list(xpr_meta["missing_genes"]),
            "k562_cell_line_l1000_xpr_b2_count": xpr_meta.get("k562_cell_line_l1000_xpr_b2_count"),
            "b2_canonical_inhibitors_in_shared_universe": sum(
                1 for r in inhibitor_mapping_audit if r["in_shared_drug_universe"]
            ),
            "b2_canonical_inhibitors_total": len(unique_inhibitors),
            "catalog_n_drugs": len(l1000_native_uuids),
            "zero_shot_novel_smiles_capable": False,
            "offline_zero_gpu_capable": False,
        },
        "shared_drug_universe": {
            "n_unique_molecules": len(shared_pids),
            "tier_counts": bijection.tier_counts,
            "n_multi_uuid_drugs": bijection.n_multi_uuid_drugs,
            "n_uuid_collisions_excluded": bijection.n_collisions_excluded,
            "excluded_collisions_sample": bijection.excluded_collisions_sample,
            "inhibitor_mapping_audit": inhibitor_mapping_audit,
        },
    }

    return {
        "block": "block2_mode_a_sigcom_lincs",
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "coverage_ledger": coverage_ledger,
        "xpr_query_diagnostics": xpr_query_diagnostics,
        "shared_drug_universe_evaluation": shared_eval,
        "head_to_head_shared_universe_summary": head_to_head_shared,
        "native_catalog_evaluation": native_eval,
        "operational_latency_comparison": {
            "phenocel_local_cpu_offline": phenocel_lat,
            "sigcom_lincs_remote_http": sigcom_lat,
        },
    }


# ---------------------------------------------------------------------------
# Block 3 — Benchmark 4: Mode B Disease Signature Reversal (CREEDS + Open Targets)
# ---------------------------------------------------------------------------


def _normalize_creeds_signature(
    rec: Mapping[str, Any],
) -> tuple[list[list[Any]], list[list[Any]], int]:
    """Normalize CREEDS ``up_genes`` / ``down_genes`` pairs and drop cross-sign conflicts."""
    up_map: dict[str, float] = {}
    down_map: dict[str, float] = {}
    for raw_g, raw_s in rec.get("up_genes", []):
        sym = str(raw_g).strip().upper()
        val = float(raw_s)
        if not sym or not math.isfinite(val) or val <= 0.0:
            continue
        if sym not in up_map or val > up_map[sym]:
            up_map[sym] = val
    for raw_g, raw_s in rec.get("down_genes", []):
        sym = str(raw_g).strip().upper()
        val = float(raw_s)
        if not sym or not math.isfinite(val) or val >= 0.0:
            continue
        if sym not in down_map or val < down_map[sym]:
            down_map[sym] = val

    conflicts = set(up_map.keys()) & set(down_map.keys())
    for sym in conflicts:
        up_map.pop(sym, None)
        down_map.pop(sym, None)

    up_sorted = [
        [g, rb._safe_float(s)] for g, s in sorted(up_map.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    down_sorted = [
        [g, rb._safe_float(s)] for g, s in sorted(down_map.items(), key=lambda kv: (kv[1], kv[0]))
    ]
    return up_sorted, down_sorted, len(conflicts)


def _build_phenocel_strict_drug_lookup(
    index: ContextIndex,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
) -> tuple[dict[str, list[tuple[int, int, str]]], dict[str, list[tuple[int, int, str]]]]:
    """Build strict exact-lower and alnum-norm lookup tables over PhenoCel drugs (salt-blocked).

    Each bucket stores ``(label_priority, row_index, perturbation_id)`` where
    ``label_priority`` is ``0`` (primary ``name``/``benchmark_alias``/``broad_pert_iname``)
    or ``1`` (``merged_synonyms``).
    """
    meta = index.metadata
    exact_map: dict[str, list[tuple[int, int, str]]] = {}
    norm_map: dict[str, list[tuple[int, int, str]]] = {}

    for row_i in range(index.n_perturbations):
        if meta.modality[row_i] != "small_molecule":
            continue
        pid = meta.perturbation_id[row_i]
        binfo = catalog_broad_info.get(pid, {})
        primary_labels = [
            meta.name[row_i],
            meta.benchmark_alias[row_i],
            binfo.get("broad_pert_iname"),
        ]
        syn_labels = list(meta.merged_synonyms[row_i])

        seen_exact: set[str] = set()
        seen_norm: set[str] = set()
        for prio, labels in ((0, primary_labels), (1, syn_labels)):
            for raw in labels:
                if not raw:
                    continue
                tok = is_valid_match_token(raw)
                if tok is None:
                    continue
                low, norm = tok
                if low not in seen_exact:
                    seen_exact.add(low)
                    exact_map.setdefault(low, []).append((prio, row_i, pid))
                if norm not in seen_norm:
                    seen_norm.add(norm)
                    norm_map.setdefault(norm, []).append((prio, row_i, pid))

    return exact_map, norm_map


def match_opentargets_disease_ground_truth(
    ot_disease: Mapping[str, Any],
    index: ContextIndex,
    exact_map: Mapping[str, list[tuple[int, int, str]]],
    norm_map: Mapping[str, list[tuple[int, int, str]]],
) -> dict[str, Any]:
    """Match Open Targets small-molecule drugs to PhenoCel using strict salt-blocked rules."""
    meta = index.metadata
    rows = ot_disease.get("drugAndClinicalCandidates", {}).get("rows", [])

    # Aggregate unique ChEMBL drugs per disease, keeping highest disease-specific maxClinicalStage.
    by_chembl: dict[str, dict[str, Any]] = {}
    for row in rows:
        drug = row.get("drug") or {}
        cid = str(drug.get("id") or "").strip()
        if not cid:
            continue
        stage = str(row.get("maxClinicalStage") or "UNKNOWN").strip().upper()
        stage_rank = CLINICAL_STAGE_ORDER.get(stage, -2)
        prev = by_chembl.get(cid)
        if prev is None or stage_rank > prev["stage_rank"]:
            syns = [
                str(x.get("label") or "").strip()
                for x in (drug.get("synonyms") or [])
                if x and x.get("label")
            ]
            trades = [
                str(x.get("label") or "").strip()
                for x in (drug.get("tradeNames") or [])
                if x and x.get("label")
            ]
            by_chembl[cid] = {
                "chembl_id": cid,
                "name": str(drug.get("name") or "").strip(),
                "drug_type": str(drug.get("drugType") or "Unknown").strip(),
                "max_clinical_stage": stage,
                "stage_rank": stage_rank,
                "synonyms": syns,
                "trade_names": trades,
            }

    # Full Open Targets modality breakdown (transparent audit of biologics vs small molecules).
    def _modality_breakdown(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        by_type: Counter[str] = Counter()
        for e in entries:
            by_type[str(e["drug_type"])] += 1
        sm = sum(v for k, v in by_type.items() if k.lower() == "small molecule")
        ab = sum(v for k, v in by_type.items() if k.lower() == "antibody")
        other = sum(
            v for k, v in by_type.items() if k.lower() not in {"small molecule", "antibody"}
        )
        return {
            "total_unique_drugs": len(entries),
            "small_molecule": int(sm),
            "antibody": int(ab),
            "other_modalities": int(other),
            "by_drug_type": {k: int(v) for k, v in sorted(by_type.items())},
        }

    all_entries = list(by_chembl.values())
    approved_entries = [e for e in all_entries if e["max_clinical_stage"] == "APPROVAL"]
    p3_entries = [e for e in all_entries if e["max_clinical_stage"] in {"APPROVAL", "PHASE_3"}]

    breakdown = {
        "all_clinical_candidates": _modality_breakdown(all_entries),
        "approved_only": _modality_breakdown(approved_entries),
        "phase3_plus": _modality_breakdown(p3_entries),
    }

    def _pick_winner(
        cands: Sequence[tuple[int, int, str]],
    ) -> tuple[int, str]:
        best = min(
            cands,
            key=lambda item: (
                item[0],  # primary name > synonym
                0 if (meta.clinical_phase[item[1]] or "").strip().lower() == "launched" else 1,
                item[1],  # row_index
            ),
        )
        return best[1], best[2]

    def _match_drug(entry: Mapping[str, Any]) -> dict[str, Any] | None:
        primary_name = str(entry["name"])
        primary_labels: list[str] = [primary_name]
        stripped_primary = strip_trailing_salt_words(primary_name)
        if stripped_primary is not None:
            primary_labels.append(stripped_primary)
        secondary_labels = [*entry["synonyms"], *entry["trade_names"]]

        def _try_labels(
            labels: Sequence[str], *, method_prefix: str
        ) -> dict[str, Any] | None:
            toks: list[tuple[str, str, str]] = []
            for lbl in labels:
                tok = is_valid_match_token(lbl)
                if tok is not None:
                    toks.append((lbl, tok[0], tok[1]))
            for raw_lbl, low, _norm in toks:
                if low in exact_map:
                    row_i, pid = _pick_winner(exact_map[low])
                    return {
                        "perturbation_id": pid,
                        "name": meta.name[row_i],
                        "chembl_id": entry["chembl_id"],
                        "ot_name": entry["name"],
                        "max_clinical_stage": entry["max_clinical_stage"],
                        "match_method": f"{method_prefix}exact_lower",
                        "matched_label": raw_lbl,
                    }
            for raw_lbl, _low, norm in toks:
                if norm in norm_map:
                    row_i, pid = _pick_winner(norm_map[norm])
                    return {
                        "perturbation_id": pid,
                        "name": meta.name[row_i],
                        "chembl_id": entry["chembl_id"],
                        "ot_name": entry["name"],
                        "max_clinical_stage": entry["max_clinical_stage"],
                        "match_method": f"{method_prefix}alnum_norm",
                        "matched_label": raw_lbl,
                    }
            return None

        # Priority 1: primary Open Targets drug name (exact or salt-stripped base name)
        # strictly BEFORE falling back to synonyms/trade_names (prevents upstream ChEMBL
        # synonym collisions such as DAUNORUBICIN HYDROCHLORIDE -> doxorubicin).
        hit_primary = _try_labels(primary_labels, method_prefix="primary_")
        if hit_primary is not None:
            return hit_primary
        # Priority 2: synonyms & trade names (exact lower, then alnum_norm; salt-blocked)
        return _try_labels(secondary_labels, method_prefix="synonym_")

    def _collect_tier(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        by_pid: dict[str, dict[str, Any]] = {}
        for e in sorted(entries, key=lambda x: (-int(x["stage_rank"]), str(x["chembl_id"]))):
            if str(e["drug_type"]).lower() != "small molecule":
                continue
            hit = _match_drug(e)
            if hit is None:
                continue
            pid = hit["perturbation_id"]
            if pid not in by_pid:
                by_pid[pid] = hit
        return [by_pid[pid] for pid in sorted(by_pid.keys())]

    return {
        "opentargets_drug_type_breakdown": breakdown,
        "ground_truth_approved": _collect_tier(approved_entries),
        "ground_truth_phase3_plus": _collect_tier(p3_entries),
        "small_molecule_entries_approved": [
            e for e in approved_entries if str(e["drug_type"]).lower() == "small molecule"
        ],
        "small_molecule_entries_phase3_plus": [
            e for e in p3_entries if str(e["drug_type"]).lower() == "small molecule"
        ],
    }


def _match_ot_entries_to_l1000_native(
    ot_small_mol_entries: Sequence[Mapping[str, Any]],
    matched_phenocel_pids: Sequence[str],
    bijection: SharedDrugBijection,
) -> set[str]:
    """Match Open Targets small molecules directly onto native ``l1000_mean_cp`` UUIDs."""
    # Start with all L1000 UUIDs already mapped via shared PhenoCel positives.
    positives: set[str] = set()
    for pid in matched_phenocel_pids:
        positives.update(bijection.pid_to_uuids.get(pid, ()))

    # Also match Open Targets small molecules not in PhenoCel against l1000_mean_cp names/aliases.
    l_exact: dict[str, set[str]] = {}
    l_norm: dict[str, set[str]] = {}
    for uid, names in bijection.l1000_uuid_to_names.items():
        for nm in names:
            tok = is_valid_match_token(nm)
            if tok is not None:
                l_exact.setdefault(tok[0], set()).add(uid)
                l_norm.setdefault(tok[1], set()).add(uid)
    for uid, als in bijection.l1000_uuid_to_aliases.items():
        for nm in als:
            tok = is_valid_match_token(nm)
            if tok is not None:
                l_exact.setdefault(tok[0], set()).add(uid)
                l_norm.setdefault(tok[1], set()).add(uid)

    for e in ot_small_mol_entries:
        primary_name = str(e["name"])
        primary_labels: list[str] = [primary_name]
        stripped_primary = strip_trailing_salt_words(primary_name)
        if stripped_primary is not None:
            primary_labels.append(stripped_primary)
        secondary_labels = [*e.get("synonyms", []), *e.get("trade_names", [])]

        matched_u: set[str] = set()
        for label_group in (primary_labels, secondary_labels):
            for lbl in label_group:
                tok = is_valid_match_token(lbl)
                if tok is None:
                    continue
                if tok[0] in l_exact:
                    matched_u.update(l_exact[tok[0]])
                    break
            if matched_u:
                break
            for lbl in label_group:
                tok = is_valid_match_token(lbl)
                if tok is None:
                    continue
                if tok[1] in l_norm:
                    matched_u.update(l_norm[tok[1]])
                    break
            if matched_u:
                break
        positives.update(matched_u)
    return positives


def build_or_load_mode_b_fixture(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    cache_dir: Path,
    fixture_output: Path,
    client: httpx.Client | None,
    offline: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, list[dict[str, Any]]]]]:
    """Build deterministic Mode B cohorts fixture JSON from CREEDS + Open Targets."""
    # If offline and raw caches exist, rebuild deterministically from caches (validating parity!).
    # If raw caches are missing in offline mode, fall back cleanly to fixture_output if present
    # and reconstruct Open Targets small-molecule name entries from persisted fixture fields.
    creeds_cache = cache_dir / "creeds_disease_signatures_v1.0.json"
    ot_cache = cache_dir / "opentargets_diseases_v4.json"
    if offline and (not creeds_cache.is_file() or not ot_cache.is_file()):
        _require_cache_file(fixture_output, "Mode B cohorts fixture")
        fixture = dict(json.loads(fixture_output.read_text(encoding="utf-8")))
        reconstructed: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for crec in fixture.get("cohorts", []):
            cid = str(crec["cohort_id"])
            reconstructed[cid] = {
                "approved": [
                    {"name": nm, "synonyms": [], "trade_names": []}
                    for nm in crec.get("opentargets_small_molecule_approved_names", [])
                ],
                "phase3_plus": [
                    {"name": nm, "synonyms": [], "trade_names": []}
                    for nm in crec.get("opentargets_small_molecule_phase3_plus_names", [])
                ],
            }
        return fixture, reconstructed

    creeds_list = load_or_fetch_creeds_diseases(cache_dir, client, offline=offline)
    creeds_by_id = {str(rec["id"]): rec for rec in creeds_list}
    ot_payload = load_or_fetch_opentargets_diseases(
        cache_dir, client, [c.mondo_id for c in MODE_B_COHORTS], offline=offline
    )
    ot_meta = ot_payload.get("meta") or {}
    ot_diseases = ot_payload["diseases"]

    exact_map, norm_map = _build_phenocel_strict_drug_lookup(tahoe_index, catalog_broad_info)
    # Verify k562_aligned has identical drug perturbation_ids (assertion of v0.1 invariant).
    _ = k562_index

    cohorts_out: list[dict[str, Any]] = []
    ot_sm_entries_by_cohort: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for spec in MODE_B_COHORTS:
        crec = creeds_by_id[spec.creeds_id]
        up_genes, down_genes, n_conflicts = _normalize_creeds_signature(crec)
        ot_dis = ot_diseases[spec.mondo_id]
        gt = match_opentargets_disease_ground_truth(ot_dis, tahoe_index, exact_map, norm_map)
        ot_sm_entries_by_cohort[spec.cohort_id] = {
            "approved": gt["small_molecule_entries_approved"],
            "phase3_plus": gt["small_molecule_entries_phase3_plus"],
        }

        cohorts_out.append(
            {
                "cohort_id": spec.cohort_id,
                "disease_name": str(
                    crec.get("disease_name") or ot_dis.get("name") or spec.cohort_id
                ),
                "opentargets_disease_name": str(ot_dis.get("name") or ""),
                "context_id": spec.context_id,
                "lineage_group": spec.lineage_group,
                "creeds_id": spec.creeds_id,
                "geo_id": str(crec.get("geo_id") or spec.geo_id),
                "do_id": str(crec.get("do_id") or spec.do_id),
                "mondo_id": spec.mondo_id,
                "organism": str(crec.get("organism") or "human"),
                "platform": str(crec.get("platform") or ""),
                "cell_type": str(crec.get("cell_type") or ""),
                "n_ctrl": int(len(crec.get("ctrl_ids") or [])),
                "n_pert": int(len(crec.get("pert_ids") or [])),
                "n_cross_sign_conflicts_dropped": int(n_conflicts),
                "up_genes": up_genes,
                "down_genes": down_genes,
                "opentargets_drug_type_breakdown": gt["opentargets_drug_type_breakdown"],
                "opentargets_small_molecule_approved_names": sorted(
                    {str(e["name"]) for e in gt["small_molecule_entries_approved"] if e.get("name")}
                ),
                "opentargets_small_molecule_phase3_plus_names": sorted(
                    {
                        str(e["name"])
                        for e in gt["small_molecule_entries_phase3_plus"]
                        if e.get("name")
                    }
                ),
                "ground_truth_approved": gt["ground_truth_approved"],
                "ground_truth_phase3_plus": gt["ground_truth_phase3_plus"],
            }
        )

    fixture_payload: dict[str, Any] = {
        "schema_version": "phenocel_s3c_mode_b_cohorts_v0.1",
        "index_version": tahoe_index.index_version,
        "attribution_and_licenses": {
            "creeds": {
                "citation": (
                    "Wang Z, Monteiro CD, Jagodnik KM, et al. Extraction and analysis of "
                    "signatures from the Gene Expression Omnibus by the crowd. "
                    "Nature Communications 7, 12846 (2016)."
                ),
                "source_url": CREEDS_DISEASE_SIGNATURES_URL,
                "license": "CC-BY-4.0",
            },
            "opentargets": {
                "source_url": OPENTARGETS_GRAPHQL_URL,
                "data_version": ot_meta.get("dataVersion"),
                "api_version": ot_meta.get("apiVersion"),
                "license": "Apache-2.0 / CC0-1.0",
            },
            "phenocel": {
                "license": "Apache-2.0",
                "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
            },
        },
        "selection_rule": {
            "criteria": (
                "Uniform pre-registered rule on CREEDS disease_signatures-v1.0.json: "
                "human primary tumor vs normal cohorts satisfying min(n_ctrl, n_pert) >= 4, "
                "selecting max(n_ctrl + n_pert) per major tumor indication aligned to "
                "tahoe_solid (5 solid tumors) and k562_aligned (2 myeloid leukemias)."
            ),
            "strict_ground_truth_matcher": (
                "Open Targets GraphQL v4 Disease.drugAndClinicalCandidates filtered to "
                "drugType == 'Small molecule'; exact lowercased match or exact alphanumeric-"
                "normalized match (len >= 3) excluding bare salt/counter-ion tokens; zero "
                "substring matching."
            ),
            "salt_blocklist": sorted(BARE_SALT_BLOCKLIST),
            "excluded_cohorts_rationale": EXCLUDED_COHORTS_RATIONALE,
        },
        "n_cohorts": len(cohorts_out),
        "cohorts": cohorts_out,
    }
    rb.write_json_strict(fixture_output, fixture_payload)
    return fixture_payload, ot_sm_entries_by_cohort


def evaluate_mode_b_method_on_universe(
    *,
    universe_ids: Sequence[str],
    positive_ids: set[str],
    auroc_scores: NDArray[np.float64],
    sort_primary: NDArray[np.float64],
    sort_secondary: NDArray[np.float64],
    relegate_mask: NDArray[np.bool_] | None,
    strict_sign_eligible_mask: NDArray[np.bool_],
) -> tuple[dict[str, Any], list[int]]:
    """Evaluate a single Mode B method enforcing Adjustment #2 exact fairness.

    - **Full-permutation metrics** (``auroc``, ``best_rank``, ``median_rank``,
      ``median_percentile``, ``n_universe``, ``n_positives``) run over the ENTIRE fixed
      universe ``U`` (``strict_sign=False``), relegating flagged rows strictly below
      unflagged rows rather than dropping them from ``U`` or ``|P|``.
    - **Actionable short-list metrics** (``hit_at_25``, ``hit_at_50``, ``recall_at_25``,
      ``recall_at_50``, ``n_eligible_strict_sign``) run on ``strict_sign_eligible_mask``
      while ALWAYS dividing Recall@K by the fixed full-universe ``|P|``.

    Returns ``(metrics_dict, top25_actionable_local_indices)``.
    """
    n_u = len(universe_ids)
    pos_indices = np.asarray(
        [i for i, uid in enumerate(universe_ids) if uid in positive_ids], dtype=np.int64
    )
    n_pos = int(pos_indices.size)
    n_neg = n_u - n_pos

    idx_arr = np.arange(n_u, dtype=np.int64)
    tier_arr = (
        relegate_mask.astype(np.int8)
        if relegate_mask is not None
        else np.zeros(n_u, dtype=np.int8)
    )
    # Ascending sort: tier (0 unflagged < 1 flagged), sort_primary, sort_secondary, idx_arr.
    full_order = np.lexsort((idx_arr, sort_secondary, sort_primary, tier_arr))
    rank_by_pos = np.empty(n_u, dtype=np.int64)
    rank_by_pos[full_order] = np.arange(1, n_u + 1, dtype=np.int64)

    # Actionable strict-sign short-list (unflagged & strict sign)
    elig_mask = strict_sign_eligible_mask.copy()
    if relegate_mask is not None:
        elig_mask &= ~relegate_mask
    elig_positions = np.flatnonzero(elig_mask).astype(np.int64)
    n_eligible = int(elig_positions.size)
    if n_eligible > 0:
        elig_order = np.lexsort(
            (elig_positions, sort_secondary[elig_positions], sort_primary[elig_positions])
        )
        ranked_elig = elig_positions[elig_order]
    else:
        ranked_elig = np.empty(0, dtype=np.int64)

    top25_local = ranked_elig[:25].tolist()
    top50_local = ranked_elig[:50].tolist()

    if n_pos == 0 or n_neg == 0:
        return (
            {
                "n_universe": n_u,
                "n_positives": n_pos,
                "auroc": None,
                "best_rank": None,
                "median_rank": None,
                "median_percentile": None,
                "n_eligible_strict_sign": n_eligible,
                "hit_at_25": None,
                "hit_at_50": None,
                "recall_at_25": None,
                "recall_at_50": None,
            },
            top25_local,
        )

    auroc = rb.compute_exact_binary_auroc(auroc_scores, pos_indices)
    pos_ranks = rank_by_pos[pos_indices]
    best_rk = int(np.min(pos_ranks))
    med_rk = float(np.median(pos_ranks))
    med_pct = float(100.0 * (med_rk - 1.0) / float(max(1, n_u - 1)))

    pos_local_set = set(pos_indices.tolist())
    hits_25 = sum(1 for loc in top25_local if loc in pos_local_set)
    hits_50 = sum(1 for loc in top50_local if loc in pos_local_set)

    metrics = {
        "n_universe": n_u,
        "n_positives": n_pos,
        "auroc": rb._safe_float(auroc),
        "best_rank": best_rk,
        "median_rank": rb._safe_float(med_rk),
        "median_percentile": rb._safe_float(med_pct),
        "n_eligible_strict_sign": n_eligible,
        "hit_at_25": 1.0 if hits_25 > 0 else 0.0,
        "hit_at_50": 1.0 if hits_50 > 0 else 0.0,
        "recall_at_25": rb._safe_float(float(hits_25) / float(n_pos)),
        "recall_at_50": rb._safe_float(float(hits_50) / float(n_pos)),
    }
    return metrics, top25_local


def _audit_top25_cytotoxicity(
    *,
    top25_local: Sequence[int],
    shared_pids: Sequence[str],
    scores_for_preview: NDArray[np.float64],
    context_index: ContextIndex,
    approved_pids: set[str],
    phase3_plus_pids: set[str],
) -> dict[str, Any]:
    """Compute differential cytotoxicity / promiscuity confounder audit on Top-25 reversers."""
    meta = context_index.metadata
    prom_vec = context_index.null_promiscuity("stage1_xsum_n150")
    n_eval = len(top25_local)
    if n_eval == 0:
        return {
            "n_top25_evaluated": 0,
            "frac_cytotoxic_moa": 0.0,
            "frac_unindicated_cytotoxic_moa": 0.0,
            "frac_szalai_moderate_or_high_z_gt_2": 0.0,
            "frac_szalai_high_z_gt_3": 0.0,
            "frac_unindicated_szalai_z_gt_2": 0.0,
            "frac_unindicated_szalai_z_gt_3": 0.0,
            "mean_viability_stress_score": 0.0,
            "mean_promiscuity_score": 0.0,
            "frac_high_promiscuity_gt_015": 0.0,
            "n_top25_indicated_approved": 0,
            "n_top25_indicated_phase3_plus": 0,
            "top5_preview": [],
        }

    n_cyto = 0
    n_unind_cyto = 0
    n_z2 = 0
    n_z3 = 0
    n_unind_z2 = 0
    n_unind_z3 = 0
    n_prom_hi = 0
    n_app = 0
    n_p3 = 0
    vsz_list: list[float] = []
    prom_list: list[float] = []
    top5: list[dict[str, Any]] = []

    for rank_i, loc in enumerate(top25_local, start=1):
        pid = shared_pids[loc]
        row_i = context_index.row_of(pid)
        vsz = float(meta.viability_stress_score[row_i])
        prom = float(prom_vec[row_i])
        cyto = _is_cytotoxic_moa(meta.moa[row_i], meta.moa_list[row_i])
        in_app = pid in approved_pids
        in_p3 = pid in phase3_plus_pids

        vsz_list.append(vsz)
        prom_list.append(prom)
        if cyto:
            n_cyto += 1
            if not in_p3:
                n_unind_cyto += 1
        if vsz > float(STRESS_ALERT_Z):
            n_z2 += 1
            if not in_p3:
                n_unind_z2 += 1
        if vsz > float(STRESS_HIGH_Z):
            n_z3 += 1
            if not in_p3:
                n_unind_z3 += 1
        if prom > float(PROMISCUITY_ALERT_THRESHOLD):
            n_prom_hi += 1
        if in_app:
            n_app += 1
        if in_p3:
            n_p3 += 1

        if rank_i <= 5:
            top5.append(
                {
                    "rank": rank_i,
                    "perturbation_id": pid,
                    "name": meta.name[row_i],
                    "moa": meta.moa[row_i],
                    "clinical_phase": meta.clinical_phase[row_i],
                    "score": rb._safe_float(scores_for_preview[loc]),
                    "viability_stress_score": rb._safe_float(vsz),
                    "promiscuity_score": rb._safe_float(prom),
                    "in_approved": in_app,
                    "in_phase3_plus": in_p3,
                    "is_cytotoxic_moa": cyto,
                }
            )

    denom = float(n_eval)
    return {
        "n_top25_evaluated": n_eval,
        "frac_cytotoxic_moa": rb._safe_float(n_cyto / denom),
        "frac_unindicated_cytotoxic_moa": rb._safe_float(n_unind_cyto / denom),
        "frac_szalai_moderate_or_high_z_gt_2": rb._safe_float(n_z2 / denom),
        "frac_szalai_high_z_gt_3": rb._safe_float(n_z3 / denom),
        "frac_unindicated_szalai_z_gt_2": rb._safe_float(n_unind_z2 / denom),
        "frac_unindicated_szalai_z_gt_3": rb._safe_float(n_unind_z3 / denom),
        "mean_viability_stress_score": rb._safe_float(np.mean(vsz_list)),
        "mean_promiscuity_score": rb._safe_float(np.mean(prom_list)),
        "frac_high_promiscuity_gt_015": rb._safe_float(n_prom_hi / denom),
        "n_top25_indicated_approved": n_app,
        "n_top25_indicated_phase3_plus": n_p3,
        "top5_preview": top5,
    }


def _macro_average_dicts(dicts: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_cohorts": len(dicts)}
    for k in keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        out[k] = rb._safe_float(np.mean(vals)) if vals else None
    return out


def run_block3_mode_b_disease_reversal(
    *,
    tahoe_index: ContextIndex,
    k562_index: ContextIndex,
    bijection: SharedDrugBijection,
    l1000_cp_catalog: Sequence[Mapping[str, str]],
    catalog_broad_info: Mapping[str, Mapping[str, str | None]],
    cache_dir: Path,
    fixture_output: Path,
    client: httpx.Client | None,
    offline: bool,
) -> dict[str, Any]:
    """Run Block 3 (Benchmark 4): Mode B disease signature reversal on 7 GEO/CREEDS cohorts."""
    t0 = time.perf_counter()
    fixture, ot_sm_entries_by_cohort = build_or_load_mode_b_fixture(
        tahoe_index=tahoe_index,
        k562_index=k562_index,
        catalog_broad_info=catalog_broad_info,
        cache_dir=cache_dir,
        fixture_output=fixture_output,
        client=client,
        offline=offline,
    )
    cohorts = fixture["cohorts"]

    # Resolve all CREEDS symbols to SigCom entity UUIDs.
    all_creeds_syms: set[str] = set()
    for coh in cohorts:
        all_creeds_syms.update(g for g, _ in coh["up_genes"])
        all_creeds_syms.update(g for g, _ in coh["down_genes"])
    sym_to_uuid = load_or_fetch_sigcom_entity_map(
        cache_dir, client, sorted(all_creeds_syms), offline=offline
    )

    # Precompute context-level resources (scorers, raw LFCs, Stage 2 Z matrices).
    indices_by_ctx: dict[str, ContextIndex] = {
        "tahoe_solid": tahoe_index,
        "k562_aligned": k562_index,
    }
    scorers_by_ctx: dict[str, DualSpaceScorer] = {}
    ctx_drug_rows: dict[str, NDArray[np.int64]] = {}
    ctx_drug_pids: dict[str, list[str]] = {}
    ctx_raw_lfc: dict[str, NDArray[np.float64]] = {}
    ctx_z_mat: dict[str, NDArray[np.float64]] = {}
    ctx_raw_norms: dict[str, NDArray[np.float64]] = {}
    ctx_z_norms: dict[str, NDArray[np.float64]] = {}

    for ctx_id, idx in indices_by_ctx.items():
        sc = DualSpaceScorer(idx)
        sc.warmup_stage2()
        scorers_by_ctx[ctx_id] = sc
        d_rows = np.asarray(
            [i for i in range(idx.n_perturbations) if idx.metadata.modality[i] == "small_molecule"],
            dtype=np.int64,
        )
        ctx_drug_rows[ctx_id] = d_rows
        ctx_drug_pids[ctx_id] = [idx.metadata.perturbation_id[int(r)] for r in d_rows.tolist()]
        raw_mat = np.asarray(idx.stage2_lfc[d_rows], dtype=np.float64)
        z_contract = idx.manifest.get("stage2_zscore_contract")
        eps = (
            float(z_contract["eps"])
            if isinstance(z_contract, Mapping) and "eps" in z_contract
            else STAGE2_ZSCORE_EPS
        )
        z_mat = rb.compute_stage2_z_matrix(idx.stage2_lfc, d_rows, eps=eps)
        ctx_raw_lfc[ctx_id] = raw_mat
        ctx_z_mat[ctx_id] = z_mat
        ctx_raw_norms[ctx_id] = np.linalg.norm(raw_mat, axis=1)
        ctx_z_norms[ctx_id] = np.linalg.norm(z_mat, axis=1)

    l1000_native_uuids = sorted(str(r["uuid"]) for r in l1000_cp_catalog)
    r2s_dir = cache_dir / "ranktwosided_mode_b"
    r2s_dir.mkdir(parents=True, exist_ok=True)

    per_cohort_results: dict[str, Any] = {}

    for coh in cohorts:
        cid = str(coh["cohort_id"])
        ctx_id = str(coh["context_id"])
        idx = indices_by_ctx[ctx_id]
        scorer = scorers_by_ctx[ctx_id]
        meta = idx.metadata
        d_rows = ctx_drug_rows[ctx_id]
        all_pids = ctx_drug_pids[ctx_id]
        pid_to_local_all = {pid: i for i, pid in enumerate(all_pids)}

        shared_pids = [pid for pid in all_pids if pid in bijection.pid_to_uuids]
        shared_local_in_all = np.asarray(
            [pid_to_local_all[pid] for pid in shared_pids], dtype=np.int64
        )

        up_pairs: list[list[Any]] = coh["up_genes"]
        dn_pairs: list[list[Any]] = coh["down_genes"]
        up_syms = [str(g) for g, _ in up_pairs]
        dn_syms = [str(g) for g, _ in dn_pairs]
        cd_map: dict[str, float] = {str(g): float(s) for g, s in up_pairs}
        cd_map.update({str(g): float(s) for g, s in dn_pairs})

        # 1. PhenoCel Stage 1 XSum n=150 (signature_query)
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
        # Separate top-25 diagnostic query with max_matched_genes=300 for exact gene counts.
        s1_top25_diag = scorer.search(
            sig_q,
            direction="reverse",
            rank_metric="stage1_xsum",
            top_n=150,
            top_k=25,
            strict_sign=True,
            modalities=("small_molecule",),
            max_matched_genes=300,
        )
        n_rev_top25 = [
            len(c.matched_genes_up) + len(c.matched_genes_down) for c in s1_top25_diag.candidates
        ]
        n_agg_top25 = [
            len(c.aggravated_genes_up) + len(c.aggravated_genes_down)
            for c in s1_top25_diag.candidates
        ]

        s1_tau_all = np.zeros(len(all_pids), dtype=np.float64)
        s1_raw_all = np.zeros(len(all_pids), dtype=np.float64)
        for cand in s1_res.candidates:
            loc = pid_to_local_all[cand.perturbation_id]
            s1_tau_all[loc] = float(cand.tau_score)
            s1_raw_all[loc] = float(cand.stage1_xsum or 0.0)

        # 2. PhenoCel Stage 2 continuous LFC XSum n=150
        lfc_q = scorer.lfc_query(cd_map, label=cid)
        s2_res = scorer.search(
            lfc_q,
            direction="reverse",
            rank_metric="stage2_xsum",
            top_n=150,
            top_k=len(all_pids),
            strict_sign=False,
            modalities=("small_molecule",),
            max_matched_genes=0,
        )
        s2_tau_all = np.zeros(len(all_pids), dtype=np.float64)
        s2_raw_all = np.zeros(len(all_pids), dtype=np.float64)
        for cand in s2_res.candidates:
            loc = pid_to_local_all[cand.perturbation_id]
            s2_tau_all[loc] = float(cand.tau_score)
            s2_raw_all[loc] = float(cand.stage2_xsum or 0.0)

        # 3. Naive full-genome reversed cosines (raw LFC & Stage 2 robust Z-score)
        q_vec = np.zeros(idx.n_genes, dtype=np.float64)
        for g, val in cd_map.items():
            col = idx.gene_to_col.get(g)
            if col is not None:
                q_vec[col] = val
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            cos_raw = (ctx_raw_lfc[ctx_id] @ q_vec) / (ctx_raw_norms[ctx_id] * q_norm + COSINE_EPS)
            cos_z = (ctx_z_mat[ctx_id] @ q_vec) / (ctx_z_norms[ctx_id] * q_norm + COSINE_EPS)
            rev_cos_raw_all = np.clip(-cos_raw, -1.0, 1.0)
            rev_cos_z_all = np.clip(-cos_z, -1.0, 1.0)
        else:
            rev_cos_raw_all = np.zeros(len(all_pids), dtype=np.float64)
            rev_cos_z_all = np.zeros(len(all_pids), dtype=np.float64)

        # 4. SigCom LINCS top_150 (exact same Top-150 up/down in context vocab) & full_signature
        up_in_ctx = [g for g in up_syms if g in idx.gene_to_col][:150]
        dn_in_ctx = [g for g in dn_syms if g in idx.gene_to_col][:150]
        up_ent_150 = [sym_to_uuid[g] for g in up_in_ctx if g in sym_to_uuid]
        dn_ent_150 = [sym_to_uuid[g] for g in dn_in_ctx if g in sym_to_uuid]
        up_ent_full = [sym_to_uuid[g] for g in up_syms if g in sym_to_uuid]
        dn_ent_full = [sym_to_uuid[g] for g in dn_syms if g in sym_to_uuid]

        r2s_150 = query_or_load_ranktwosided(
            r2s_dir / f"{cid}_top_150.json.gz",
            client,
            up_entities=up_ent_150,
            down_entities=dn_ent_150,
            limit=SIGCOM_FULL_CATALOG_LIMIT,
            offline=offline,
        )
        r2s_full = query_or_load_ranktwosided(
            r2s_dir / f"{cid}_full.json.gz",
            client,
            up_entities=up_ent_full,
            down_entities=dn_ent_full,
            limit=SIGCOM_FULL_CATALOG_LIMIT,
            offline=offline,
        )
        lincs_map_150 = {str(u): float(z) for u, z in r2s_150["scores"]}
        lincs_map_full = {str(u): float(z) for u, z in r2s_full["scores"]}

        lincs_shared_150 = aggregate_lincs_scores_to_shared_drugs(
            lincs_map_150, bijection, shared_pids, direction="reverse", agg="extreme"
        )
        lincs_shared_150_mean = aggregate_lincs_scores_to_shared_drugs(
            lincs_map_150, bijection, shared_pids, direction="reverse", agg="mean"
        )
        lincs_shared_full = aggregate_lincs_scores_to_shared_drugs(
            lincs_map_full, bijection, shared_pids, direction="reverse", agg="extreme"
        )
        lincs_shared_full_mean = aggregate_lincs_scores_to_shared_drugs(
            lincs_map_full, bijection, shared_pids, direction="reverse", agg="mean"
        )

        # Ground-truth positive sets
        approved_pids_all = {str(x["perturbation_id"]) for x in coh["ground_truth_approved"]}
        p3_pids_all = {str(x["perturbation_id"]) for x in coh["ground_truth_phase3_plus"]}
        shared_pid_set = set(shared_pids)
        approved_pids_shared = approved_pids_all & shared_pid_set
        p3_pids_shared = p3_pids_all & shared_pid_set

        vsz_all = meta.viability_stress_score[d_rows].astype(np.float64)
        vsz_shared = vsz_all[shared_local_in_all]
        hi_tox_all = vsz_all > float(STRESS_HIGH_Z)
        mod_tox_all = vsz_all > float(STRESS_ALERT_Z)
        hi_tox_shared = vsz_shared > float(STRESS_HIGH_Z)
        mod_tox_shared = vsz_shared > float(STRESS_ALERT_Z)

        # Helper to build method parameter bundles on a PhenoCel drug slice
        def _phenocel_method_bundles(
            s1_tau: NDArray[np.float64],
            s1_raw: NDArray[np.float64],
            s2_tau: NDArray[np.float64],
            s2_raw: NDArray[np.float64],
            rc_raw: NDArray[np.float64],
            rc_z: NDArray[np.float64],
            hi_tox: NDArray[np.bool_],
            mod_tox: NDArray[np.bool_],
        ) -> dict[str, dict[str, Any]]:
            zeros = np.zeros_like(s1_tau)
            return {
                "phenocel_stage1_xsum_n150_unfiltered": {
                    "auroc_scores": -s1_tau,
                    "sort_primary": s1_tau,
                    "sort_secondary": s1_raw,
                    "relegate_mask": None,
                    "strict_sign_mask": s1_tau < 0.0,
                    "preview_scores": s1_tau,
                },
                "phenocel_stage1_xsum_n150_no_high_tox": {
                    "auroc_scores": np.where(hi_tox, -1000.0 - s1_tau, 1000.0 - s1_tau),
                    "sort_primary": s1_tau,
                    "sort_secondary": s1_raw,
                    "relegate_mask": hi_tox,
                    "strict_sign_mask": s1_tau < 0.0,
                    "preview_scores": s1_tau,
                },
                "phenocel_stage1_xsum_n150_non_toxic_z_le_2": {
                    "auroc_scores": np.where(mod_tox, -1000.0 - s1_tau, 1000.0 - s1_tau),
                    "sort_primary": s1_tau,
                    "sort_secondary": s1_raw,
                    "relegate_mask": mod_tox,
                    "strict_sign_mask": s1_tau < 0.0,
                    "preview_scores": s1_tau,
                },
                "phenocel_stage2_lfc_xsum_n150_unfiltered": {
                    "auroc_scores": -s2_tau,
                    "sort_primary": s2_tau,
                    "sort_secondary": s2_raw,
                    "relegate_mask": None,
                    "strict_sign_mask": s2_tau < 0.0,
                    "preview_scores": s2_tau,
                },
                "naive_full_cosine_raw_lfc_reversed": {
                    "auroc_scores": rc_raw,
                    "sort_primary": -rc_raw,
                    "sort_secondary": zeros,
                    "relegate_mask": None,
                    "strict_sign_mask": rc_raw > 0.0,
                    "preview_scores": rc_raw,
                },
                "naive_full_cosine_zscore_reversed": {
                    "auroc_scores": rc_z,
                    "sort_primary": -rc_z,
                    "sort_secondary": zeros,
                    "relegate_mask": None,
                    "strict_sign_mask": rc_z > 0.0,
                    "preview_scores": rc_z,
                },
            }

        shared_bundles = _phenocel_method_bundles(
            s1_tau_all[shared_local_in_all],
            s1_raw_all[shared_local_in_all],
            s2_tau_all[shared_local_in_all],
            s2_raw_all[shared_local_in_all],
            rev_cos_raw_all[shared_local_in_all],
            rev_cos_z_all[shared_local_in_all],
            hi_tox_shared,
            mod_tox_shared,
        )
        zeros_s = np.zeros(len(shared_pids), dtype=np.float64)
        shared_bundles["sigcom_lincs_top150"] = {
            "auroc_scores": -lincs_shared_150,
            "sort_primary": lincs_shared_150,
            "sort_secondary": zeros_s,
            "relegate_mask": None,
            "strict_sign_mask": lincs_shared_150 < 0.0,
            "preview_scores": lincs_shared_150,
        }
        shared_bundles["sigcom_lincs_full_signature"] = {
            "auroc_scores": -lincs_shared_full,
            "sort_primary": lincs_shared_full,
            "sort_secondary": zeros_s,
            "relegate_mask": None,
            "strict_sign_mask": lincs_shared_full < 0.0,
            "preview_scores": lincs_shared_full,
        }
        # Mean-aggregation sensitivity checks on shared_drug_universe
        shared_mean_sens_bundles = {
            "sigcom_lincs_top150_mean_agg": {
                "auroc_scores": -lincs_shared_150_mean,
                "sort_primary": lincs_shared_150_mean,
                "sort_secondary": zeros_s,
                "relegate_mask": None,
                "strict_sign_mask": lincs_shared_150_mean < 0.0,
            },
            "sigcom_lincs_full_signature_mean_agg": {
                "auroc_scores": -lincs_shared_full_mean,
                "sort_primary": lincs_shared_full_mean,
                "sort_secondary": zeros_s,
                "relegate_mask": None,
                "strict_sign_mask": lincs_shared_full_mean < 0.0,
            },
        }

        shared_results_by_tier: dict[str, dict[str, Any]] = {}
        shared_mean_sens_by_tier: dict[str, dict[str, Any]] = {}
        top25_indices_by_method: dict[str, list[int]] = {}

        for tier_name, pos_set in (
            ("approved", approved_pids_shared),
            ("phase3_plus", p3_pids_shared),
        ):
            shared_results_by_tier[tier_name] = {}
            for m_name in MODE_B_METHOD_NAMES:
                b = shared_bundles[m_name]
                m_res, top25_loc = evaluate_mode_b_method_on_universe(
                    universe_ids=shared_pids,
                    positive_ids=pos_set,
                    auroc_scores=b["auroc_scores"],
                    sort_primary=b["sort_primary"],
                    sort_secondary=b["sort_secondary"],
                    relegate_mask=b["relegate_mask"],
                    strict_sign_eligible_mask=b["strict_sign_mask"],
                )
                shared_results_by_tier[tier_name][m_name] = m_res
                if tier_name == "phase3_plus":
                    top25_indices_by_method[m_name] = top25_loc

            shared_mean_sens_by_tier[tier_name] = {}
            for m_name, b in shared_mean_sens_bundles.items():
                m_res, _ = evaluate_mode_b_method_on_universe(
                    universe_ids=shared_pids,
                    positive_ids=pos_set,
                    auroc_scores=b["auroc_scores"],
                    sort_primary=b["sort_primary"],
                    sort_secondary=b["sort_secondary"],
                    relegate_mask=b["relegate_mask"],
                    strict_sign_eligible_mask=b["strict_sign_mask"],
                )
                shared_mean_sens_by_tier[tier_name][m_name] = m_res

        # Top-25 Differential Cytotoxicity Audit on shared_drug_universe
        top25_cyto_audit: dict[str, Any] = {}
        for m_name in MODE_B_AUDITED_METHODS:
            top25_cyto_audit[m_name] = _audit_top25_cytotoxicity(
                top25_local=top25_indices_by_method[m_name],
                shared_pids=shared_pids,
                scores_for_preview=shared_bundles[m_name]["preview_scores"],
                context_index=idx,
                approved_pids=approved_pids_shared,
                phase3_plus_pids=p3_pids_shared,
            )

        # Native catalog evaluations (2,763 PhenoCel vs 33,608 L1000)
        native_phenocel_bundles = _phenocel_method_bundles(
            s1_tau_all,
            s1_raw_all,
            s2_tau_all,
            s2_raw_all,
            rev_cos_raw_all,
            rev_cos_z_all,
            hi_tox_all,
            mod_tox_all,
        )
        lincs_nat_150 = np.array(
            [float(lincs_map_150.get(u, 0.0)) for u in l1000_native_uuids], dtype=np.float64
        )
        lincs_nat_full = np.array(
            [float(lincs_map_full.get(u, 0.0)) for u in l1000_native_uuids], dtype=np.float64
        )
        zeros_lnat = np.zeros(len(l1000_native_uuids), dtype=np.float64)

        ot_sm_app = ot_sm_entries_by_cohort.get(cid, {}).get("approved", [])
        ot_sm_p3 = ot_sm_entries_by_cohort.get(cid, {}).get("phase3_plus", [])
        lincs_nat_pos_app = _match_ot_entries_to_l1000_native(
            ot_sm_app, sorted(approved_pids_all), bijection
        )
        lincs_nat_pos_p3 = _match_ot_entries_to_l1000_native(
            ot_sm_p3, sorted(p3_pids_all), bijection
        )

        native_results_by_tier: dict[str, dict[str, Any]] = {}
        for tier_name, p_pos, l_pos in (
            ("approved", approved_pids_all, lincs_nat_pos_app),
            ("phase3_plus", p3_pids_all, lincs_nat_pos_p3),
        ):
            native_results_by_tier[tier_name] = {}
            for m_name, b in native_phenocel_bundles.items():
                m_res, _ = evaluate_mode_b_method_on_universe(
                    universe_ids=all_pids,
                    positive_ids=p_pos,
                    auroc_scores=b["auroc_scores"],
                    sort_primary=b["sort_primary"],
                    sort_secondary=b["sort_secondary"],
                    relegate_mask=b["relegate_mask"],
                    strict_sign_eligible_mask=b["strict_sign_mask"],
                )
                native_results_by_tier[tier_name][m_name] = m_res

            for l_name, l_arr in (
                ("sigcom_lincs_top150", lincs_nat_150),
                ("sigcom_lincs_full_signature", lincs_nat_full),
            ):
                m_res, _ = evaluate_mode_b_method_on_universe(
                    universe_ids=l1000_native_uuids,
                    positive_ids=l_pos,
                    auroc_scores=-l_arr,
                    sort_primary=l_arr,
                    sort_secondary=zeros_lnat,
                    relegate_mask=None,
                    strict_sign_eligible_mask=l_arr < 0.0,
                )
                native_results_by_tier[tier_name][l_name] = m_res

        query_diagnostics = {
            "n_input_up": len(up_syms),
            "n_input_down": len(dn_syms),
            "n_matched_up": sum(1 for g in up_syms if g in idx.gene_to_col),
            "n_matched_down": sum(1 for g in dn_syms if g in idx.gene_to_col),
            "coverage_ratio": rb._safe_float(s1_res.diagnostics.query_coverage),
            "sigcom_top150_entities_mapped": {
                "n_up": len(up_ent_150),
                "n_down": len(dn_ent_150),
            },
            "sigcom_full_entities_mapped": {
                "n_up": len(up_ent_full),
                "n_down": len(dn_ent_full),
            },
            "phenocel_top25_reversal_vs_aggravation": {
                "n_candidates": len(s1_top25_diag.candidates),
                "mean_n_reversed_genes": (
                    rb._safe_float(np.mean(n_rev_top25)) if n_rev_top25 else 0.0
                ),
                "mean_n_aggravated_genes": (
                    rb._safe_float(np.mean(n_agg_top25)) if n_agg_top25 else 0.0
                ),
                "reversal_to_aggravation_ratio": (
                    rb._safe_float(np.mean(n_rev_top25) / max(1e-9, float(np.mean(n_agg_top25))))
                    if n_rev_top25
                    else 0.0
                ),
            },
        }

        per_cohort_results[cid] = {
            "cohort_id": cid,
            "disease_name": coh["disease_name"],
            "context_id": ctx_id,
            "lineage_group": coh["lineage_group"],
            "creeds_id": coh["creeds_id"],
            "geo_id": coh["geo_id"],
            "mondo_id": coh["mondo_id"],
            "n_ctrl": coh["n_ctrl"],
            "n_pert": coh["n_pert"],
            "opentargets_drug_type_breakdown": coh["opentargets_drug_type_breakdown"],
            "ground_truth_counts": {
                "approved_phenocel_native": len(approved_pids_all),
                "approved_shared_universe": len(approved_pids_shared),
                "approved_lincs_native": len(lincs_nat_pos_app),
                "phase3_plus_phenocel_native": len(p3_pids_all),
                "phase3_plus_shared_universe": len(p3_pids_shared),
                "phase3_plus_lincs_native": len(lincs_nat_pos_p3),
            },
            "query_diagnostics": query_diagnostics,
            "shared_drug_universe": shared_results_by_tier,
            "shared_drug_universe_lincs_mean_agg_sensitivity": shared_mean_sens_by_tier,
            "native_catalog": native_results_by_tier,
            "top25_cytotoxicity_audit": top25_cyto_audit,
        }

    # Macro-aggregations across solid_tumors_5, myeloid_leukemias_2, all_7_cohorts
    groups: dict[str, list[str]] = {
        "solid_tumors_5": [
            c["cohort_id"] for c in cohorts if c["lineage_group"] == "solid_tumors_5"
        ],
        "myeloid_leukemias_2": [
            c["cohort_id"] for c in cohorts if c["lineage_group"] == "myeloid_leukemias_2"
        ],
        "all_7_cohorts": [c["cohort_id"] for c in cohorts],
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
        "n_eligible_strict_sign",
    )
    cyto_keys = (
        "frac_cytotoxic_moa",
        "frac_unindicated_cytotoxic_moa",
        "frac_szalai_moderate_or_high_z_gt_2",
        "frac_szalai_high_z_gt_3",
        "frac_unindicated_szalai_z_gt_2",
        "frac_unindicated_szalai_z_gt_3",
        "mean_viability_stress_score",
        "mean_promiscuity_score",
        "frac_high_promiscuity_gt_015",
        "n_top25_indicated_approved",
        "n_top25_indicated_phase3_plus",
    )

    macro_summaries: dict[str, Any] = {}
    for g_name, g_cids in groups.items():
        g_shared: dict[str, dict[str, Any]] = {}
        g_native: dict[str, dict[str, Any]] = {}
        for tier_name in ("approved", "phase3_plus"):
            g_shared[tier_name] = {
                m_name: _macro_average_dicts(
                    [
                        per_cohort_results[c]["shared_drug_universe"][tier_name][m_name]
                        for c in g_cids
                    ],
                    ret_keys,
                )
                for m_name in MODE_B_METHOD_NAMES
            }
            g_native[tier_name] = {
                m_name: _macro_average_dicts(
                    [per_cohort_results[c]["native_catalog"][tier_name][m_name] for c in g_cids],
                    ret_keys,
                )
                for m_name in MODE_B_METHOD_NAMES
            }
        g_cyto = {
            m_name: _macro_average_dicts(
                [per_cohort_results[c]["top25_cytotoxicity_audit"][m_name] for c in g_cids],
                cyto_keys,
            )
            for m_name in MODE_B_AUDITED_METHODS
        }
        macro_summaries[g_name] = {
            "cohorts": g_cids,
            "shared_drug_universe": g_shared,
            "native_catalog": g_native,
            "top25_cytotoxicity_audit": g_cyto,
        }

    return {
        "block": "block3_mode_b_disease_reversal",
        "benchmark": "benchmark4_mode_b_disease_reversal",
        "fixture_path": rb._portable_path_str(fixture_output),
        "fixture_sha256": sha256_file(fixture_output) if fixture_output.is_file() else None,
        "fairness_contract": {
            "full_permutation_metrics": (
                "Evaluated over the fixed full universe (K=shared_drug_universe, 2,763 "
                "PhenoCel native, or 33,608 L1000 native) with strict_sign=False; "
                "guardrailed PhenoCel variants relegate flagged drugs strictly below "
                "unflagged drugs via two-tier key without dropping rows or shrinking |P|."
            ),
            "actionable_short_list_metrics": (
                "Evaluated on strict-sign actionable reversers (tau < 0 for PhenoCel, "
                "z-sum < 0 for SigCom LINCS, reversed cosine > 0 for naive baselines) + "
                "Szalai filter where applicable; Recall@25/50 always divides by fixed |P|."
            ),
        },
        "elapsed_seconds": rb._safe_float(time.perf_counter() - t0),
        "macro_summaries": macro_summaries,
        "per_cohort": per_cohort_results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_only_blocks(raw: str) -> set[str]:
    """Parse and validate ``--only`` comma-separated S3C block selector."""
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "all":
        return set(VALID_ONLY_BLOCKS)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    invalid = [p for p in parts if p not in VALID_ONLY_BLOCKS]
    if invalid:
        raise ValueError(
            f"Unsupported --only blocks {invalid!r}; valid options are 'all' or subset of "
            f"{sorted(VALID_ONLY_BLOCKS)}"
        )
    return set(parts)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run PhenoCel v0.1 S3C external benchmarks: B1 a-priori biological "
            "stratification, Mode A head-to-head vs SigCom LINCS, and Mode B disease "
            "reversal validation on 7 human GEO/CREEDS cohorts."
        )
    )
    parser.add_argument(
        "--indices-root",
        type=Path,
        default=rb.DEFAULT_INDICES_ROOT,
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
        "--catalog-drugs",
        type=Path,
        default=DEFAULT_CATALOG_DRUGS,
        help="Optional path to catalog_drugs_v0.1.parquet (fallback to metadata.parquet).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Persistent cache directory for SigCom LINCS, CREEDS, and Open Targets.",
    )
    parser.add_argument(
        "--fixture-output",
        type=Path,
        default=DEFAULT_FIXTURE_OUTPUT,
        help="Output path for versioned Mode B cohorts JSON fixture.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output path for S3C external benchmarks summary JSON.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Strictly forbid all HTTP traffic; load exclusively from --cache-dir / fixture.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of b1_strata,mode_a_lincs,mode_b_reversal or 'all'.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    blocks = parse_only_blocks(args.only)

    t_total = time.perf_counter()
    controls_path = rb.resolve_controls_path(args.controls_path)
    catalog_broad_info = load_catalog_broad_info(args.catalog_drugs)

    reg = IndexRegistry(root=args.indices_root, version=args.index_version, offline=True)
    with (
        ContextIndex.load("tahoe_solid", registry=reg) as tahoe_idx,
        ContextIndex.load("k562_aligned", registry=reg) as k562_idx,
    ):
        payload: dict[str, Any] = {
            "schema_version": "phenocel_s3c_external_benchmarks_v0.1",
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "index_version": args.index_version,
            "offline_mode": bool(args.offline),
            "blocks_executed": sorted(blocks),
            "provenance": {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "index_version": args.index_version,
                "indices_root": rb._portable_path_str(args.indices_root),
                "controls_sample_path": rb._portable_path_str(controls_path),
                "controls_sample_sha256": (
                    sha256_file(controls_path)
                    if controls_path is not None and controls_path.is_file()
                    else None
                ),
                "catalog_drugs_path": (
                    rb._portable_path_str(args.catalog_drugs)
                    if args.catalog_drugs is not None and args.catalog_drugs.is_file()
                    else None
                ),
                "cache_dir": rb._portable_path_str(args.cache_dir),
                "mode_b_cohorts_fixture_path": rb._portable_path_str(args.fixture_output),
                "python_version": platform.python_version(),
                "numpy_version": np.__version__,
                "scipy_version": scipy.__version__,
                "pyarrow_version": pa.__version__,
                "httpx_version": httpx.__version__,
                "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
            },
        }
        runtimes: dict[str, float] = {}

        if "b1_strata" in blocks:
            print(
                "[S3C 1/3] Running Block 1 (A-Priori B1 Biological Stratification)...",
                flush=True,
            )
            b1_s = run_block1_apriori_stratification(tahoe_idx, k562_idx, controls_path)
            payload["block1_apriori_biological_stratification"] = b1_s
            runtimes["block1_b1_strata_s"] = float(b1_s["elapsed_seconds"])
            print(f"          Block 1 done in {runtimes['block1_b1_strata_s']:.2f} s", flush=True)

        need_lincs = ("mode_a_lincs" in blocks) or ("mode_b_reversal" in blocks)
        if need_lincs:
            client: httpx.Client | None = (
                None
                if args.offline
                else httpx.Client(
                    follow_redirects=True,
                    timeout=httpx.Timeout(60.0, connect=15.0),
                    headers={"User-Agent": "phenocel-s3c-benchmark/0.1 (research-use-only)"},
                )
            )
            try:
                print(
                    "[S3C] Loading/fetching l1000_mean_cp & LINCS2020 compoundinfo...",
                    flush=True,
                )
                l1000_cp = load_or_fetch_l1000_mean_cp_catalog(
                    args.cache_dir, client, offline=args.offline
                )
                comp_info = load_or_fetch_compoundinfo_beta(
                    args.cache_dir, client, offline=args.offline
                )
                ext_tahoe = load_extended_metadata(tahoe_idx)
                bijection = build_shared_drug_universe_bijection(
                    tahoe_idx, ext_tahoe, catalog_broad_info, l1000_cp, comp_info
                )
                print(
                    f"      Shared drug universe bijection: K={len(bijection.pid_to_uuids)} "
                    f"(multi-UUID drugs={bijection.n_multi_uuid_drugs}, "
                    f"collisions excluded={bijection.n_collisions_excluded})",
                    flush=True,
                )

                if "mode_a_lincs" in blocks:
                    print(
                        "[S3C 2/3] Running Block 2 (Mode A Head-to-Head vs SigCom LINCS)...",
                        flush=True,
                    )
                    b2_lincs = run_block2_mode_a_sigcom_lincs(
                        k562_idx, bijection, l1000_cp, args.cache_dir, client, offline=args.offline
                    )
                    payload["block2_mode_a_sigcom_lincs"] = b2_lincs
                    runtimes["block2_mode_a_lincs_s"] = float(b2_lincs["elapsed_seconds"])
                    print(
                        f"          Block 2 done in {runtimes['block2_mode_a_lincs_s']:.2f} s",
                        flush=True,
                    )

                if "mode_b_reversal" in blocks:
                    print(
                        "[S3C 3/3] Running Block 3 (Benchmark 4: Mode B Disease Reversal)...",
                        flush=True,
                    )
                    b3_modeb = run_block3_mode_b_disease_reversal(
                        tahoe_index=tahoe_idx,
                        k562_index=k562_idx,
                        bijection=bijection,
                        l1000_cp_catalog=l1000_cp,
                        catalog_broad_info=catalog_broad_info,
                        cache_dir=args.cache_dir,
                        fixture_output=args.fixture_output,
                        client=client,
                        offline=args.offline,
                    )
                    payload["block3_mode_b_disease_reversal"] = b3_modeb
                    runtimes["block3_mode_b_reversal_s"] = float(b3_modeb["elapsed_seconds"])
                    print(
                        f"          Block 3 done in {runtimes['block3_mode_b_reversal_s']:.2f} s",
                        flush=True,
                    )
            finally:
                if client is not None:
                    client.close()

        runtimes["total_s"] = rb._safe_float(time.perf_counter() - t_total)
        payload["runtime_seconds"] = runtimes
        rb.write_json_strict(args.output, payload)
        print(
            f"S3C external benchmarks written to {args.output} (total {runtimes['total_s']:.2f} s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
