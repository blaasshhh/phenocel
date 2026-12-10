"""Modal GPU Empirical Decision Gates (B + C) for PhenoCel v0.2 design.

Executes Stage 1 generation on ``NVIDIA L40S`` via ``vllm==0.34.0`` for:
- **Gate B1** (30 essential/pathway genes x 2 contexts [authentic non-tumor ``RPE1``
  from Replogle ``rpe1_raw_bulk_01.h5ad`` + ``K562``] x 3 repeats = 180 tasks) +
  **Gate B1-secondary** Stage-1-only drug probe (10 drugs @ 0.5 uM on ``rpe1_renorm``
  x 3 repeats = 30 tasks; NEVER Stage 2 decoded!).
- **Gate B2a** Dual-CRISPRi in ``K562`` (12 forward + 6 reverse pairs x 3 repeats = 54 tasks).
- **Gate B2b** Dual-Drug in ``Tahoe`` @ 0.5 uM
  (10 forward + 5 reverse pairs x 3 repeats = 45 tasks).
- **Gate C** Dose-Response (40 drugs from ``K_shared=262`` x 3 doses ``[0.05, 0.5, 5.0]``
  x 3 repeats = 360 tasks) + Format Control (10 drugs @ ``"5.0 uM"`` x 3 repeats = 30 tasks).
Total: **699 tasks**.

Pipeline stages:
1. ``--stage plan`` (CPU, $0, Zero-Modal, optional ``--offline``): ensures CellGemma
   assets & ``rpe1_raw_bulk_01.h5ad`` (MD5-verified), builds authentic ``RPE1`` control
   profiles (``12,496.0`` UMIs) & ``rpe1_renorm`` (``1,543.0`` UMIs, 100% ordinal
   invariance), resolves all 699 tasks + 6-task smoke panel, verifies 100% SHA-256
   prompt parity against ``PromptBuilder`` / ``wrap_gemma4_turn``, and emits compact
   manifests into ``.cache/v2_gates_gpu/manifests/``.
2. ``--stage smoke`` (Modal ``1 x L40S``, target < $0.15): runs 6 smoke tasks across
   all new modalities, audits formatting/tokens/leakage/throughput on CPU, and saves
   cost projections to ``.cache/v2_gates_gpu/smoke_results.json``.
3. ``--stage run --max-budget-usd 2.50 --resume`` (Modal ``1 x L40S``): enforces hard
   pre-flight smoke & budget gate, runs all 699 tasks sorted by ``(template_group, task_id)``
   with ``<= 100``-task checkpoints keyed by ``(task_id, prompt_sha256)``, single-task
   fallback, double circuit breaker, mid-run budget guard, and automatic local download.
4. ``--stage download``: downloads run JSONLs from ``phenocel-index-staging:/v2_g2/``.
5. ``--stage analyze`` (CPU, $0, ``--offline`` capable, Zero-Modal, Zero-PyTorch):
   reconstructs Stage 1 consensus + pure-NumPy Stage 2 profiles (strictly native
   decoders; ZERO Stage 2 decoding on ``b1_rpe1_drug_stage1_only``), evaluates
   Gates B1, B1-secondary, B2a, B2b, and C with all 4 Architect Adjustments and
   pre-registered decision blocks, and writes ``benchmarks/v2_gates_b_c.json``.

Strict module invariants:
- NO ``from __future__ import annotations`` (``modal==1.7.0`` requires runtime-evaluated
  annotations on ``modal.parameter()``; only ``int, str, bool`` permitted).
- ZERO unconditional top-level imports of ``torch``, ``transformers``, ``vllm``,
  ``modal``, ``h5py``, ``rdkit``, ``pandas``, ``sklearn``, ``phenocel.*``, ``pyarrow``,
  ``scipy``, ``huggingface_hub``, or ``httpx``.
- STRICTLY FORBIDDEN to compute or emit global absolute-expression Pearson anywhere.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import numpy as np

# ---------------------------------------------------------------------------
# Pinned model, sampling, Replogle RPE1, and Modal infrastructure constants
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"
SERVING_ENGINE: Final[str] = "vllm==0.34.0"

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"
STAGING_VOLUME_NAME: Final[str] = "phenocel-index-staging"
STAGING_MOUNT_PATH: Final[str] = "/staging"
STAGING_V2G2_PREFIX: Final[str] = "v2_g2"

DEFAULT_WORK_DIR: Final[Path] = Path(".cache/v2_gates_gpu")
DEFAULT_OUTPUT: Final[Path] = Path("benchmarks/v2_gates_b_c.json")
DEFAULT_V2_CACHE: Final[Path] = Path(".cache/v2_gates")
DEFAULT_CATALOG_DIR: Final[Path] = Path(".cache/catalogs/v0.1")
DEFAULT_INDICES_ROOT: Final[Path] = Path(".cache/indices")

DEFAULT_GPU: Final[str] = "L40S"
L40S_HOURLY_USD: Final[float] = 1.95
GPU_HOURLY_USD: Final[dict[str, float]] = {
    "L40S": L40S_HOURLY_USD,
    "A100": 2.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}
DEFAULT_MAX_BUDGET_USD: Final[float] = 2.50
S2B_VERIFIED_L40S_TOK_S: Final[float] = 1679.0
BUDGET_SAFETY_MARGIN: Final[float] = 1.35
ROOFLINE_BATCH_EFFICIENCY: Final[float] = 0.35

MAX_MODEL_LEN: Final[int] = 12288
MAX_NEW_TOKENS: Final[int] = 4096
SAMPLING_TEMPERATURE: Final[float] = 0.7
SAMPLING_TOP_P: Final[float] = 0.95
SAMPLING_TOP_K: Final[int] = 64
N_REPEATS: Final[int] = 3
DEFAULT_CHECKPOINT_TASKS: Final[int] = 100

RPE1_RAW_BULK_URL: Final[str] = "https://ndownloader.figshare.com/files/35775581"
RPE1_RAW_BULK_MD5: Final[str] = "74765fa87635467a869ea972356ae0e7"
RPE1_RAW_BULK_FILENAME: Final[str] = "rpe1_raw_bulk_01.h5ad"
RPE1_NORM_BULK_FILENAME: Final[str] = "rpe1_normalized_bulk_01.h5ad"
K562_NORM_BULK_FILENAME: Final[str] = "K562_essential_normalized_bulk_01.h5ad"
RPE1_TARGET_UMI: Final[float] = 12496.0
TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0

COSINE_EPS: Final[float] = 1e-12
STAGE2_ZSCORE_EPS: Final[float] = 1e-8
STRESS_ALERT_Z: Final[float] = 2.0
STRESS_HIGH_Z: Final[float] = 3.0

SZALAI_STRESS_UP: Final[tuple[str, ...]] = (
    "DDIT3",
    "ATF3",
    "ATF4",
    "CDKN1A",
    "GADD45A",
    "HSPA1A",
)
SZALAI_PROLIF_DOWN: Final[tuple[str, ...]] = (
    "MKI67",
    "TOP2A",
    "CDK1",
    "BIRC5",
)

CIRCUIT_BREAKER_MIN_TASKS: Final[int] = 50
CIRCUIT_BREAKER_HEAD_TOKENS: Final[int] = 500
CIRCUIT_BREAKER_MAX_ERROR_RATE: Final[float] = 0.01
CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE: Final[float] = 0.01
CIRCUIT_BREAKER_MAX_MALFORMED_RATE: Final[float] = 0.08

SUPPORTED_STAGES: Final[tuple[str, ...]] = ("plan", "smoke", "run", "download", "analyze")

# Exact verbatim CellGemma preamble (mirrors phenocel.inference.prompt_builder.PREAMBLE).
PREAMBLE: Final[str] = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

_FORBIDDEN_BODY_TOKENS: Final[tuple[str, ...]] = (
    "<|think|>",
    "<bos>",
    "<|turn>",
    "<turn|>",
)

_LEAKAGE_PATTERNS: Final[tuple[str, ...]] = (
    "<|think|>",
    "<|turn>",
    "<turn|>",
    "<bos>",
    "as an ai",
    "here is the",
    "here are the",
    "the residual",
    "target:",
    "source:",
)

_SIGNED_GENE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[+-][A-Z0-9][A-Za-z0-9._-]*$")

# ---------------------------------------------------------------------------
# Deterministic Gate B & Gate C Panel Specifications (699 tasks total)
# ---------------------------------------------------------------------------

GATE_B1_GENES_WITH_PATHWAY: Final[tuple[tuple[str, str], ...]] = (
    ("AURKB", "mitosis_kinase"),
    ("BCR", "bcr_abl_signaling"),
    ("DHFR", "folate_metabolism"),
    ("MTOR", "mtor_signaling"),
    ("MYC", "oncogene_tf"),
    ("PSMB5", "proteasome"),
    ("RRM1", "nucleotide_synthesis"),
    ("RRM2", "nucleotide_synthesis"),
    ("TOP2A", "dna_topology"),
    ("XPO1", "nuclear_export"),
    ("PSMA1", "proteasome"),
    ("PSMB2", "proteasome"),
    ("RPL5", "ribosome"),
    ("RPS6", "ribosome"),
    ("EIF3A", "translation_initiation"),
    ("CDK1", "cell_cycle_kinase"),
    ("PLK1", "mitosis_kinase"),
    ("CHEK1", "dna_damage_checkpoint"),
    ("PCNA", "dna_replication"),
    ("KIF11", "mitotic_kinesin"),
    ("SF3B1", "spliceosome"),
    ("SNRPD1", "spliceosome"),
    ("PRPF8", "spliceosome"),
    ("U2AF1", "spliceosome"),
    ("POLR2A", "rna_pol_ii"),
    ("BRD4", "chromatin_bet"),
    ("MED1", "mediator_transcription"),
    ("SUPT5H", "transcription_elongation"),
    ("HSPA5", "er_chaperone_upr"),
    ("FDPS", "mevalonate_pathway"),
)

GATE_B1_SECONDARY_RPE1_DRUGS: Final[tuple[str, ...]] = (
    "bortezomib",
    "panobinostat",
    "doxorubicin",
    "trametinib",
    "osimertinib",
    "palbociclib",
    "everolimus",
    "paclitaxel",
    "verapamil",
    "azithromycin",
)

GATE_B2A_DUAL_CRISPR_PAIRS: Final[tuple[tuple[str, str, str, bool], ...]] = (
    ("PSMB5", "PSMA1", "same_complex", True),
    ("RRM1", "RRM2", "same_complex", True),
    ("SF3B1", "PRPF8", "same_complex", False),
    ("RPL5", "RPS6", "same_complex", False),
    ("PSMB5", "MTOR", "orthogonal_pathway", True),
    ("MYC", "AURKB", "orthogonal_pathway", True),
    ("TOP2A", "SF3B1", "orthogonal_pathway", True),
    ("XPO1", "HSPA5", "orthogonal_pathway", True),
    ("CDK1", "BRD4", "orthogonal_pathway", False),
    ("MTOR", "EIF3A", "related_axis", False),
    ("POLR2A", "SUPT5H", "related_axis", False),
    ("BCR", "MYC", "related_axis", False),
)

GATE_B2B_DUAL_DRUG_PAIRS: Final[tuple[tuple[str, str, str, bool], ...]] = (
    ("dabrafenib", "trametinib", "vertical_pathway", True),
    ("vemurafenib", "trametinib", "vertical_pathway", False),
    ("osimertinib", "trametinib", "bypass_resistance", True),
    ("alpelisib", "palbociclib", "cross_pathway", True),
    ("palbociclib", "everolimus", "cross_pathway", False),
    ("bortezomib", "panobinostat", "proteostasis_epigenetic", True),
    ("venetoclax", "bortezomib", "apoptosis_proteostasis", False),
    ("doxorubicin", "olaparib", "dna_damage_repair", True),
    ("paclitaxel", "everolimus", "mitosis_mtor", False),
    ("erlotinib", "everolimus", "rtk_mtor", False),
)

GATE_C_DOSES_UM: Final[tuple[float, ...]] = (0.05, 0.5, 5.0)

GATE_C_DRUG_STRATA: Final[dict[str, tuple[str, ...]]] = {
    "intracellular_oncology": (
        "idarubicin",
        "belinostat",
        "doxorubicin",
        "dabrafenib",
        "panobinostat",
        "venetoclax",
        "alpelisib",
        "paclitaxel",
        "vemurafenib",
        "trametinib",
        "osimertinib",
        "palbociclib",
        "everolimus",
        "bortezomib",
        "gemcitabine",
        "sirolimus",
        "methotrexate",
        "olaparib",
        "erlotinib",
        "docetaxel",
    ),
    "neuro_cardiovascular": (
        "phenylephrine",
        "vilanterol",
        "macitentan",
        "verapamil",
        "ivabradine",
        "ranolazine",
        "benztropine-mesylate",
        "aliskiren-hemifumarate",
        "acetazolamide",
        "escitalopram",
    ),
    "anti_infective_other": (
        "dihydroartemisinin",
        "posaconazole",
        "azithromycin",
        "doxycycline",
        "lopinavir",
        "homoharringtonine",
        "lonafarnib",
        "digitoxin",
        "celecoxib",
        "allopurinol",
    ),
}

GATE_C_ANTI_INFECTIVE_SUBSTRATA: Final[dict[str, tuple[str, ...]]] = {
    "anti_infective": (
        "dihydroartemisinin",
        "posaconazole",
        "azithromycin",
        "doxycycline",
        "lopinavir",
    ),
    "other_metabolic_immune": (
        "homoharringtonine",
        "lonafarnib",
        "digitoxin",
        "celecoxib",
        "allopurinol",
    ),
}

GATE_C_FORMAT_CONTROL_DRUGS: Final[tuple[str, ...]] = (
    "idarubicin",
    "belinostat",
    "dabrafenib",
    "trametinib",
    "bortezomib",
    "erlotinib",
    "verapamil",
    "escitalopram",
    "azithromycin",
    "homoharringtonine",
)


class BatchQualityAbortError(RuntimeError):
    """Raised when error or malformed-token rate breaches the double circuit breaker."""


class BudgetLimitAbortError(RuntimeError):
    """Raised when projected or active GPU spend would exceed ``--max-budget-usd``."""


# ---------------------------------------------------------------------------
# Pure-Python container-safe helpers (stdlib + numpy ONLY)
# ---------------------------------------------------------------------------


def sanitize_json_payload(payload: Any) -> Any:
    """Round-trip remote Modal return payloads through strict JSON (no NaN/TorchVersion)."""
    return json.loads(json.dumps(payload, allow_nan=False))


def compute_task_seed(task_id: str, prompt_sha256: str) -> int:
    """Return a deterministic 31-bit seed from ``(task_id, prompt_sha256)``."""
    digest = hashlib.sha256(f"{task_id}|{prompt_sha256}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def format_concentration_um_pure(concentration_um: float) -> str:
    """Format a strictly positive micromolar concentration identically to ``prompt_builder``."""
    if isinstance(concentration_um, bool) or not math.isfinite(concentration_um):
        raise ValueError(f"concentration_um must be finite (got {concentration_um!r})")
    if concentration_um <= 0.0:
        raise ValueError(f"concentration_um must be > 0 (got {concentration_um!r})")
    dec = Decimal(str(float(concentration_um)))
    formatted = format(dec, "f")
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{formatted} uM"


def _format_atomic_perturbation_block(
    spec_dict: Mapping[str, Any],
    kg_map: Mapping[str, str],
    *,
    task_label: str = "",
) -> str:
    """Format one atomic ``small_molecule`` or ``crispr_knockdown`` perturbation block."""
    modality = str(spec_dict["modality"])
    if modality == "small_molecule":
        drug_name = str(spec_dict.get("drug_name") or spec_dict.get("name") or "").strip()
        smiles = str(spec_dict.get("smiles") or "").strip()
        override = spec_dict.get("concentration_str_override")
        conc = spec_dict.get("concentration_um")
        if not drug_name or not smiles:
            raise ValueError(
                f"small_molecule spec {task_label!r} missing drug_name or smiles"
            )
        if isinstance(override, str) and override.strip():
            conc_str = override.strip()
        elif conc is not None:
            conc_str = format_concentration_um_pure(float(conc))
        else:
            raise ValueError(
                f"small_molecule spec {task_label!r} missing concentration_um / override"
            )
        return f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {conc_str}"

    if modality == "crispr_knockdown":
        gene_symbol = (
            str(spec_dict.get("gene_symbol") or spec_dict.get("name") or "").strip().upper()
        )
        if not gene_symbol:
            raise ValueError(f"crispr_knockdown spec {task_label!r} missing gene_symbol")
        if gene_symbol not in kg_map:
            raise KeyError(f"Missing kg_sentences entry for CRISPRi gene {gene_symbol!r}")
        sentence = str(kg_map[gene_symbol]).strip()
        if not sentence or sentence.upper() == gene_symbol:
            raise ValueError(
                f"Invalid kg_sentences entry for {gene_symbol!r}: must be descriptive text, "
                "never blank or a bare gene symbol"
            )
        return f"Gene knockdown: {sentence}"

    raise ValueError(f"Unsupported atomic modality {modality!r} in {task_label!r}")


def reconstruct_turn_prompt(
    task: Mapping[str, Any],
    templates: Mapping[str, Any],
    *,
    verify_sha256: bool = True,
) -> str:
    """Reconstruct exact Gemma 4 turn prompt for small_molecule, crispr_knockdown, or combinatorial.

    Supports optional ``concentration_str_override`` for the Gate C ``"5.0 uM"`` format
    control branch. Enforces zero forbidden control tokens, verbatim ``PREAMBLE``,
    non-conversational Gemma 4 turn wrapper, and bit-exact ``prompt_sha256`` verification.
    """
    task_label = str(task.get("task_id") or "")
    modality = str(task["modality"])
    kg_map: Mapping[str, str] = templates["kg_sentences"]

    if modality in ("small_molecule", "crispr_knockdown"):
        perturbation_text = _format_atomic_perturbation_block(
            task, kg_map, task_label=task_label
        )
    elif modality == "combinatorial":
        components = task.get("components")
        if not isinstance(components, Sequence) or isinstance(components, (str, bytes)):
            raise ValueError(f"combinatorial task {task_label!r} missing components list")
        if len(components) < 2:
            raise ValueError(
                f"combinatorial task {task_label!r} requires >= 2 components "
                f"(got {len(components)})"
            )
        blocks: list[str] = []
        for idx, comp in enumerate(components):
            if not isinstance(comp, Mapping):
                raise ValueError(
                    f"combinatorial task {task_label!r} component[{idx}] must be a mapping"
                )
            if str(comp.get("modality")) == "combinatorial":
                raise ValueError(
                    f"combinatorial task {task_label!r} component[{idx}] "
                    "cannot be nested combinatorial"
                )
            blocks.append(
                _format_atomic_perturbation_block(
                    comp, kg_map, task_label=f"{task_label}[{idx}]"
                )
            )
        perturbation_text = "\n".join(blocks)
    else:
        raise ValueError(f"Unsupported task modality {modality!r} for {task_label!r}")

    template_key = str(task["template_key"])
    cell_templates = templates["cell_templates"]
    if template_key not in cell_templates:
        raise KeyError(f"Missing cell template {template_key!r} in templates.json")
    tpl = cell_templates[template_key]
    preamble = str(templates["preamble"])
    if preamble != PREAMBLE:
        raise ValueError("templates.json preamble does not match verbatim PREAMBLE constant")

    body = (
        f"{preamble}\n\n"
        f"{perturbation_text}\n\n"
        f"Source: {tpl['source_genes']}\n\n"
        f"Mean Global prediction: {tpl['baseline_genes']}\n"
        "Target: "
    )
    for forbidden in _FORBIDDEN_BODY_TOKENS:
        if forbidden in body:
            raise ValueError(
                f"Reconstructed prompt body for {task_label!r} contains forbidden "
                f"control token {forbidden!r}"
            )
    prompt = f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"

    if verify_sha256:
        expected_sha = str(task.get("prompt_sha256") or "")
        actual_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Prompt SHA-256 mismatch for task {task_label!r}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
    return prompt


def validate_pretokenized_ids(
    input_ids: Sequence[int],
    bos_token_id: int | None,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_model_len: int = MAX_MODEL_LEN,
) -> list[int]:
    """Enforce single-``<bos>`` and ``len(ids) + max_new_tokens <= max_model_len``."""
    if bos_token_id is None or isinstance(bos_token_id, bool) or bos_token_id < 0:
        raise ValueError(f"Invalid bos_token_id={bos_token_id!r}; expected non-negative int")
    if isinstance(max_new_tokens, bool) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1 (got {max_new_tokens!r})")
    if isinstance(max_model_len, bool) or max_model_len < 2:
        raise ValueError(f"max_model_len must be >= 2 (got {max_model_len!r})")

    ids = [int(tok) for tok in input_ids]
    if len(ids) < 2:
        raise ValueError(f"Pre-tokenized prompt must have >= 2 tokens (got {len(ids)})")
    if ids[0] != bos_token_id:
        raise ValueError(
            f"Pre-tokenized prompt must start with bos_token_id={bos_token_id} (got {ids[0]})"
        )
    if ids[1] == bos_token_id:
        raise ValueError(
            f"Double <bos> detected in pre-tokenized prompt: [{ids[0]}, {ids[1]}]"
        )
    total_required = len(ids) + int(max_new_tokens)
    if total_required > int(max_model_len):
        raise ValueError(
            f"Prompt + generation overflow: len(ids)={len(ids)} + "
            f"max_new_tokens={max_new_tokens} = {total_required} > max_model_len={max_model_len}"
        )
    return ids


def _pretokenize_tasks(
    tasks: Sequence[Mapping[str, Any]],
    templates: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_model_len: int = MAX_MODEL_LEN,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Reconstruct, SHA-256 verify, and pre-tokenize tasks with ``add_special_tokens=False``."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(eot_id, list):
        eot_id = eot_id[0] if eot_id else None

    stop_token_ids: list[int] = []
    for tid in (eos_id, eot_id):
        if (
            isinstance(tid, int)
            and not isinstance(tid, bool)
            and tid >= 0
            and tid not in stop_token_ids
        ):
            stop_token_ids.append(tid)
    if not stop_token_ids:
        raise RuntimeError(
            f"Failed to resolve stop_token_ids (eos_token_id={eos_id!r}, eot_id={eot_id!r})"
        )

    all_input_ids: list[list[int]] = []
    max_prompt_tokens = 0
    min_prompt_tokens = sys.maxsize
    for task in tasks:
        turn_prompt = reconstruct_turn_prompt(task, templates, verify_sha256=True)
        raw_ids = tokenizer.encode(turn_prompt, add_special_tokens=False)
        task_max_new = int(task.get("max_new_tokens", MAX_NEW_TOKENS))
        valid_ids = validate_pretokenized_ids(
            raw_ids,
            bos_id,
            max_new_tokens=task_max_new,
            max_model_len=max_model_len,
        )
        all_input_ids.append(valid_ids)
        tok_len = len(valid_ids)
        if tok_len > max_prompt_tokens:
            max_prompt_tokens = tok_len
        if tok_len < min_prompt_tokens:
            min_prompt_tokens = tok_len

    info = {
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "eos_token_id": int(eos_id) if eos_id is not None else None,
        "eot_token_id": int(eot_id) if isinstance(eot_id, int) else None,
        "stop_token_ids": stop_token_ids,
        "max_prompt_tokens": int(max_prompt_tokens),
        "min_prompt_tokens": int(min_prompt_tokens) if tasks else 0,
        "max_model_len": int(max_model_len),
    }
    return all_input_ids, info


def get_template_gene_vocabs(templates: Mapping[str, Any]) -> dict[str, list[str]]:
    """Extract normalized ``tahoe``, ``k562``, ``rpe1``, and ``shared_18127`` lists."""
    raw = templates["gene_vocabs"]

    def _as_list(entry: Any) -> list[str]:
        if isinstance(entry, str):
            return entry.split()
        return [str(g).strip().upper() for g in entry]

    tahoe = _as_list(raw["tahoe"])
    k562 = _as_list(raw["k562"])
    rpe1 = _as_list(raw["rpe1"]) if "rpe1" in raw else list(k562)
    if "shared_18127" in raw:
        shared = _as_list(raw["shared_18127"])
    else:
        tahoe_set = set(tahoe)
        shared = [g for g in k562 if g in tahoe_set]
    return {"tahoe": tahoe, "k562": k562, "rpe1": rpe1, "shared_18127": shared}


def parse_and_dedup_stage1(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse Stage 1 ``+GENE``/``-GENE`` tokens with left-to-right first-occurrence-wins dedup."""
    vocab_upper = (
        valid_genes
        if isinstance(valid_genes, frozenset)
        else {str(g).upper() for g in valid_genes}
    )
    tokens = str(raw_text or "").split()

    up: list[str] = []
    down: list[str] = []
    first_sign: dict[str, str] = {}

    n_syntax_valid = 0
    n_vocab_valid = 0
    n_duplicate = 0
    n_sign_conflict = 0

    for tok in tokens:
        if not _SIGNED_GENE_TOKEN_RE.match(tok):
            continue
        n_syntax_valid += 1
        sign = tok[0]
        gene = tok[1:].upper()
        if gene not in vocab_upper:
            continue
        n_vocab_valid += 1

        prev_sign = first_sign.get(gene)
        if prev_sign is not None:
            n_duplicate += 1
            if prev_sign != sign:
                n_sign_conflict += 1
            continue

        first_sign[gene] = sign
        if sign == "+":
            up.append(gene)
        else:
            down.append(gene)

    stats = {
        "n_total_tokens": len(tokens),
        "n_syntax_valid": n_syntax_valid,
        "n_vocab_valid": n_vocab_valid,
        "n_unique_up": len(up),
        "n_unique_down": len(down),
        "n_duplicate": n_duplicate,
        "n_sign_conflict": n_sign_conflict,
    }
    return up, down, stats


def _count_syntax_tokens(
    raw_text: str,
    *,
    head_tokens: int = CIRCUIT_BREAKER_HEAD_TOKENS,
) -> tuple[int, int, int, int, bool]:
    """Return ``(full_valid, full_total, head_valid, head_total, is_late_tail_loop)``."""
    tokens = str(raw_text or "").split()
    full_total = len(tokens)
    head_limit = min(int(head_tokens), full_total)
    full_valid = 0
    head_valid = 0
    for idx, tok in enumerate(tokens):
        if _SIGNED_GENE_TOKEN_RE.match(tok):
            full_valid += 1
            if idx < head_limit:
                head_valid += 1
    head_bad = head_limit - head_valid
    tail_bad = (full_total - full_valid) - head_bad
    is_late_tail_loop = bool(
        full_total > int(head_tokens)
        and head_limit > 0
        and (float(head_bad) / float(head_limit)) <= CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE
        and tail_bad >= 20
    )
    return full_valid, full_total, head_valid, head_limit, is_late_tail_loop


def evaluate_circuit_breaker(
    n_processed: int,
    n_errors: int,
    n_syntax_valid_tokens: int,
    n_total_tokens: int,
    *,
    n_head_valid_tokens: int | None = None,
    n_head_total_tokens: int | None = None,
    n_late_tail_loop_seqs: int = 0,
    min_tasks: int = CIRCUIT_BREAKER_MIN_TASKS,
    max_error_rate: float = CIRCUIT_BREAKER_MAX_ERROR_RATE,
    max_head_malformed_rate: float = CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE,
    max_malformed_rate: float = CIRCUIT_BREAKER_MAX_MALFORMED_RATE,
) -> dict[str, Any]:
    """Evaluate double circuit breaker (error <= 1%, head500 malformed <= 1%, full <= 8%)."""
    error_rate = float(n_errors) / float(max(1, n_processed))
    if n_total_tokens > 0:
        malformed_rate = 1.0 - (float(n_syntax_valid_tokens) / float(n_total_tokens))
    elif n_processed > n_errors:
        malformed_rate = 1.0
    else:
        malformed_rate = 0.0

    eff_head_valid = (
        int(n_syntax_valid_tokens) if n_head_valid_tokens is None else int(n_head_valid_tokens)
    )
    eff_head_total = (
        int(n_total_tokens) if n_head_total_tokens is None else int(n_head_total_tokens)
    )
    if eff_head_total > 0:
        head_malformed_rate = 1.0 - (float(eff_head_valid) / float(eff_head_total))
    elif n_processed > n_errors:
        head_malformed_rate = 1.0
    else:
        head_malformed_rate = 0.0

    triggered = False
    reasons: list[str] = []
    if n_processed >= int(min_tasks):
        if error_rate > float(max_error_rate):
            triggered = True
            reasons.append(f"error_rate={error_rate:.4f} > {max_error_rate:.4f}")
        if head_malformed_rate > float(max_head_malformed_rate):
            triggered = True
            reasons.append(
                f"head500_malformed_token_rate={head_malformed_rate:.4f} > "
                f"{max_head_malformed_rate:.4f}"
            )
        if malformed_rate > float(max_malformed_rate):
            triggered = True
            reasons.append(f"malformed_token_rate={malformed_rate:.4f} > {max_malformed_rate:.4f}")

    return {
        "triggered": triggered,
        "reasons": reasons,
        "n_processed": int(n_processed),
        "n_errors": int(n_errors),
        "error_rate": float(error_rate),
        "head500_malformed_token_rate": float(head_malformed_rate),
        "malformed_token_rate": float(malformed_rate),
        "n_head_valid_tokens": int(eff_head_valid),
        "n_head_total_tokens": int(eff_head_total),
        "n_syntax_valid_tokens": int(n_syntax_valid_tokens),
        "n_total_tokens": int(n_total_tokens),
        "n_late_tail_loop_seqs": int(n_late_tail_loop_seqs),
    }


def load_completed_task_keys(jsonl_path: Path) -> set[tuple[str, str]]:
    """Return ``(task_id, prompt_sha256)`` keys that completed with ``error is None``."""
    if not jsonl_path.exists():
        return set()
    completed: set[tuple[str, str]] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        tid = rec.get("task_id")
        sha = rec.get("prompt_sha256")
        if (
            isinstance(tid, str)
            and tid
            and isinstance(sha, str)
            and sha
            and rec.get("error") is None
        ):
            completed.add((tid, sha))
    return completed


def append_jsonl_records(jsonl_path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Append UTF-8 LF JSONL records atomically with flush."""
    if not records:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def _normalize_finish_reason(raw_reason: Any) -> str:
    if isinstance(raw_reason, Mapping):
        raw_reason = raw_reason.get("type", "unknown")
    val = str(raw_reason or "unknown").lower()
    if val in {"stop", "eos", "eot", "eos_or_eot", "matched"}:
        return "eos_or_eot"
    if val in {"length", "max_tokens", "max_new_tokens"}:
        return "length"
    return val


def _query_gpu_name_no_cuda_init() -> str:
    """Query GPU name via ``nvidia-smi`` without initializing CUDA in parent."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        first = next((line.strip() for line in out.splitlines() if line.strip()), "")
        return first or "unknown-gpu"
    except Exception:
        return "unknown-gpu"


def _iter_chunks(items: Sequence[Any], chunk_size: int) -> list[list[Any]]:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def _build_output_record(
    task: Mapping[str, Any],
    *,
    prompt_token_count: int,
    raw_text: str,
    generated_token_count: int,
    finish_reason: str,
    latency_sec: float,
    gpu_name: str,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "task_id": str(task["task_id"]),
        "gate": str(task["gate"]),
        "subgate": str(task["subgate"]),
        "experiment_context": str(task["experiment_context"]),
        "branch": str(task["branch"]),
        "decoder_name": str(task["decoder_name"]),
        "perturbation_id": str(task["perturbation_id"]),
        "name": str(task["name"]),
        "modality": str(task["modality"]),
        "repeat_idx": int(task["repeat_idx"]),
        "cell_idx": int(task["cell_idx"]),
        "template_key": str(task["template_key"]),
        "seed": int(task["seed"]),
        "prompt_sha256": str(task["prompt_sha256"]),
        "prompt_token_count": int(prompt_token_count),
        "generated_token_count": int(generated_token_count),
        "finish_reason": str(finish_reason),
        "raw_text": str(raw_text),
        "latency_sec": float(latency_sec),
        "gpu_name": str(gpu_name),
        "error": error,
    }


def detect_leakage_tokens(raw_text: str) -> list[str]:
    """Return any forbidden control-token or conversational leakage hits in ``raw_text``."""
    lowered = str(raw_text or "").lower()
    hits: list[str] = []
    for pat in _LEAKAGE_PATTERNS:
        if pat in lowered:
            hits.append(pat)
    return hits


def execute_tasks_with_engine(
    tasks: Sequence[Mapping[str, Any]],
    *,
    input_ids_by_task: Sequence[Sequence[int]],
    output_jsonl: Path,
    skipped_jsonl: Path,
    generate_batch_fn: Callable[
        [Sequence[Mapping[str, Any]], Sequence[Sequence[int]]],
        list[tuple[str, int, str]],
    ],
    gpu_name: str = "L40S",
    checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
    resume: bool = True,
    commit_fn: Callable[[], None] | None = None,
    reload_fn: Callable[[], None] | None = None,
    circuit_breaker_min_tasks: int = CIRCUIT_BREAKER_MIN_TASKS,
    max_error_rate: float = CIRCUIT_BREAKER_MAX_ERROR_RATE,
    max_head_malformed_rate: float = CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE,
    max_malformed_rate: float = CIRCUIT_BREAKER_MAX_MALFORMED_RATE,
    max_run_gpu_seconds: float | None = None,
    base_gpu_seconds: float = 0.0,
) -> dict[str, Any]:
    """Execute tasks in prefix-sorted chunks with ``<= 100``-task commits and guards."""
    if len(tasks) != len(input_ids_by_task):
        raise ValueError(
            f"tasks length ({len(tasks)}) != input_ids_by_task length ({len(input_ids_by_task)})"
        )
    if checkpoint_tasks < 1:
        raise ValueError(f"checkpoint_tasks must be >= 1 (got {checkpoint_tasks})")

    if reload_fn is not None:
        reload_fn()

    if resume:
        done_keys = load_completed_task_keys(output_jsonl)
    else:
        done_keys = set()
        for path in (output_jsonl, skipped_jsonl):
            if path.exists():
                path.unlink()
        if commit_fn is not None:
            commit_fn()

    pending_pairs: list[tuple[dict[str, Any], list[int]]] = []
    skipped_resumed = 0
    for task, ids in zip(tasks, input_ids_by_task, strict=True):
        key = (str(task["task_id"]), str(task["prompt_sha256"]))
        if key in done_keys:
            skipped_resumed += 1
        else:
            pending_pairs.append((dict(task), [int(x) for x in ids]))

    if not pending_pairs:
        return {
            "status": "ok",
            "n_total_tasks": len(tasks),
            "skipped_resumed": skipped_resumed,
            "completed_this_run": 0,
            "errors_this_run": 0,
            "total_generated_tokens": 0,
            "generation_wall_time_s": 0.0,
            "tokens_per_s": 0.0,
            "n_commits": 0,
            "head500_malformed_token_rate": 0.0,
            "malformed_token_rate": 0.0,
            "n_late_tail_loop_seqs": 0,
            "circuit_breaker": evaluate_circuit_breaker(0, 0, 0, 0),
        }

    chunks = _iter_chunks(pending_pairs, int(checkpoint_tasks))
    generation_wall_time_s = 0.0
    total_generated_tokens = 0
    n_processed = 0
    n_errors = 0
    n_syntax_valid_tokens = 0
    n_total_parsed_tokens = 0
    n_head_valid_tokens = 0
    n_head_total_tokens = 0
    n_late_tail_loop_seqs = 0
    n_commits = 0
    t_method_start = time.perf_counter()

    for chunk in chunks:
        c_tasks = [p[0] for p in chunk]
        c_ids = [p[1] for p in chunk]
        ok_records: list[dict[str, Any]] = []
        err_records: list[dict[str, Any]] = []

        try:
            t0 = time.perf_counter()
            outputs = generate_batch_fn(c_tasks, c_ids)
            elapsed = time.perf_counter() - t0
            if len(outputs) != len(c_tasks):
                raise RuntimeError(
                    f"Engine returned {len(outputs)} outputs for {len(c_tasks)} tasks"
                )
            generation_wall_time_s += elapsed
            per_item_lat = elapsed / max(1, len(c_tasks))
            for task, orig_ids, (raw_text, gen_toks, finish_reason) in zip(
                c_tasks, c_ids, outputs, strict=True
            ):
                rec = _build_output_record(
                    task,
                    prompt_token_count=len(orig_ids),
                    raw_text=str(raw_text or "").strip(),
                    generated_token_count=int(gen_toks),
                    finish_reason=_normalize_finish_reason(finish_reason),
                    latency_sec=per_item_lat,
                    gpu_name=gpu_name,
                    error=None,
                )
                ok_records.append(rec)
                total_generated_tokens += int(gen_toks)
                n_processed += 1
                sv, tv, hv, ht, late_loop = _count_syntax_tokens(rec["raw_text"])
                n_syntax_valid_tokens += sv
                n_total_parsed_tokens += tv
                n_head_valid_tokens += hv
                n_head_total_tokens += ht
                if late_loop:
                    n_late_tail_loop_seqs += 1
        except Exception as chunk_exc:
            # Isolate failures cleanly via single-task fallback without aborting the batch.
            for task, orig_ids in zip(c_tasks, c_ids, strict=True):
                try:
                    t_s0 = time.perf_counter()
                    s_outputs = generate_batch_fn([task], [orig_ids])
                    s_elapsed = time.perf_counter() - t_s0
                    if len(s_outputs) != 1:
                        raise RuntimeError(f"Expected 1 output, got {len(s_outputs)}")
                    raw_text, gen_toks, finish_reason = s_outputs[0]
                    generation_wall_time_s += s_elapsed
                    rec = _build_output_record(
                        task,
                        prompt_token_count=len(orig_ids),
                        raw_text=str(raw_text or "").strip(),
                        generated_token_count=int(gen_toks),
                        finish_reason=_normalize_finish_reason(finish_reason),
                        latency_sec=s_elapsed,
                        gpu_name=gpu_name,
                        error=None,
                    )
                    ok_records.append(rec)
                    total_generated_tokens += int(gen_toks)
                    n_processed += 1
                    sv, tv, hv, ht, late_loop = _count_syntax_tokens(rec["raw_text"])
                    n_syntax_valid_tokens += sv
                    n_total_parsed_tokens += tv
                    n_head_valid_tokens += hv
                    n_head_total_tokens += ht
                    if late_loop:
                        n_late_tail_loop_seqs += 1
                except Exception as item_exc:
                    n_processed += 1
                    n_errors += 1
                    err_records.append(
                        _build_output_record(
                            task,
                            prompt_token_count=len(orig_ids),
                            raw_text="",
                            generated_token_count=0,
                            finish_reason="error",
                            latency_sec=0.0,
                            gpu_name=gpu_name,
                            error=(
                                f"{type(item_exc).__name__}: {item_exc} "
                                f"(chunk: {type(chunk_exc).__name__}: {chunk_exc})"
                            ),
                        )
                    )

        append_jsonl_records(output_jsonl, ok_records)
        append_jsonl_records(skipped_jsonl, err_records)
        if commit_fn is not None:
            commit_fn()
        n_commits += 1

        cb = evaluate_circuit_breaker(
            n_processed,
            n_errors,
            n_syntax_valid_tokens,
            n_total_parsed_tokens,
            n_head_valid_tokens=n_head_valid_tokens,
            n_head_total_tokens=n_head_total_tokens,
            n_late_tail_loop_seqs=n_late_tail_loop_seqs,
            min_tasks=circuit_breaker_min_tasks,
            max_error_rate=max_error_rate,
            max_head_malformed_rate=max_head_malformed_rate,
            max_malformed_rate=max_malformed_rate,
        )
        if cb["triggered"]:
            raise BatchQualityAbortError(
                "Circuit breaker triggered after checkpoint commit: "
                + "; ".join(cb["reasons"])
                + f" (processed={n_processed}, errors={n_errors})"
            )

        if max_run_gpu_seconds is not None and max_run_gpu_seconds > 0.0:
            active_sec = float(base_gpu_seconds) + (time.perf_counter() - t_method_start)
            if active_sec >= float(max_run_gpu_seconds) and n_processed < len(pending_pairs):
                raise BudgetLimitAbortError(
                    f"Mid-run GPU budget guard triggered after commit #{n_commits}: "
                    f"active_gpu_seconds={active_sec:.1f}s >= cap={max_run_gpu_seconds:.1f}s "
                    f"(completed={n_processed - n_errors}/{len(pending_pairs)})"
                )

    n_ok = n_processed - n_errors
    tok_per_s = (
        float(total_generated_tokens) / generation_wall_time_s
        if generation_wall_time_s > 0.0
        else 0.0
    )
    cb_final = evaluate_circuit_breaker(
        n_processed,
        n_errors,
        n_syntax_valid_tokens,
        n_total_parsed_tokens,
        n_head_valid_tokens=n_head_valid_tokens,
        n_head_total_tokens=n_head_total_tokens,
        n_late_tail_loop_seqs=n_late_tail_loop_seqs,
        min_tasks=circuit_breaker_min_tasks,
        max_error_rate=max_error_rate,
        max_head_malformed_rate=max_head_malformed_rate,
        max_malformed_rate=max_malformed_rate,
    )
    return {
        "status": "ok",
        "n_total_tasks": len(tasks),
        "skipped_resumed": skipped_resumed,
        "completed_this_run": n_ok,
        "errors_this_run": n_errors,
        "total_generated_tokens": int(total_generated_tokens),
        "generation_wall_time_s": float(generation_wall_time_s),
        "tokens_per_s": float(tok_per_s),
        "n_commits": int(n_commits),
        "head500_malformed_token_rate": float(cb_final["head500_malformed_token_rate"]),
        "malformed_token_rate": float(cb_final["malformed_token_rate"]),
        "n_late_tail_loop_seqs": int(n_late_tail_loop_seqs),
        "circuit_breaker": cb_final,
    }


# ---------------------------------------------------------------------------
# CPU Stage 1 Helpers (lazy imports of phenocel, h5py, pyarrow, scipy, httpx)
# ---------------------------------------------------------------------------


def _compute_file_md5(path: Path) -> str:
    hasher = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_or_require_file(
    url: str,
    dest_path: Path,
    *,
    offline: bool,
    expected_md5: str | None = None,
    label: str = "artifact",
) -> Path:
    """Atomic MD5-verified downloader that strictly honors ``--offline``."""
    if dest_path.is_file():
        if expected_md5 is not None:
            actual_md5 = _compute_file_md5(dest_path)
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

    import httpx

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    hasher = hashlib.md5()
    try:
        with (
            httpx.Client(
                timeout=httpx.Timeout(30.0, read=600.0), follow_redirects=True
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


def _decode_h5_str_array(raw: Any) -> list[str]:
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
    """Read string/categorical AnnData column supporting legacy ``__categories`` & modern format."""
    import h5py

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


def _read_h5_matrix(x_node: Any) -> np.ndarray:
    """Read dense or CSR/CSC HDF5 ``X`` matrix into float64 ndarray."""
    import h5py

    if isinstance(x_node, h5py.Dataset):
        return np.asarray(x_node[:], dtype=np.float64)
    if isinstance(x_node, h5py.Group) and {"data", "indices", "indptr"} <= set(x_node.keys()):
        from scipy import sparse

        shape_attr = x_node.attrs.get("shape")
        if shape_attr is None:
            raise ValueError("Sparse HDF5 X group is missing 'shape' attribute")
        shape = tuple(int(v) for v in shape_attr)
        enc = str(x_node.attrs.get("encoding-type", "csr_matrix")).lower()
        mat_cls = sparse.csc_matrix if "csc" in enc else sparse.csr_matrix
        mat = mat_cls((x_node["data"][:], x_node["indices"][:], x_node["indptr"][:]), shape=shape)
        return np.asarray(mat.toarray(), dtype=np.float64)
    raise ValueError(f"Unsupported HDF5 X node type: {type(x_node).__name__}")


def load_cellgemma_assets_v2(
    *,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Load CellGemma controls, KG sentences, mean deltas, and ``tahoe/k562/rpe1`` decoders."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    from phenocel.index.alignment import load_controls_sample
    from phenocel.inference.decoder_numpy import NumPyExpressionDecoder

    def _resolve(rel_path: str) -> Path:
        if artifacts_dir is not None:
            candidate = artifacts_dir / rel_path
            if candidate.is_file():
                return candidate
        cached = try_to_load_from_cache(MODEL_ID, rel_path, revision=MODEL_REVISION)
        if isinstance(cached, str) and Path(cached).is_file():
            return Path(cached)
        if offline:
            raise FileNotFoundError(
                f"Offline mode active and HF asset {MODEL_ID}@{MODEL_REVISION}:{rel_path} "
                "is not in local cache"
            )
        downloaded = hf_hub_download(
            repo_id=MODEL_ID,
            filename=rel_path,
            revision=MODEL_REVISION,
            local_files_only=False,
        )
        return Path(downloaded)

    controls_path = _resolve("controls_sample.json")
    tahoe_controls = load_controls_sample(controls_path, "tahoe")
    k562_controls = load_controls_sample(controls_path, "k562")
    kg_sentences_raw: dict[str, str] = json.loads(
        _resolve("kg_sentences.json").read_text(encoding="utf-8")
    )
    kg_sentences = {str(k).upper(): str(v) for k, v in kg_sentences_raw.items()}

    decoders: dict[str, Any] = {}
    mean_deltas: dict[str, dict[str, float]] = {}
    decoder_paths: dict[str, dict[str, str]] = {}
    for dec_name in ("tahoe", "k562", "rpe1"):
        md_path = _resolve(f"decoders/{dec_name}/mean_delta_global.json")
        cfg_path = _resolve(f"decoders/{dec_name}/config.json")
        wt_path = _resolve(f"decoders/{dec_name}/model.safetensors")
        mean_deltas[dec_name] = json.loads(md_path.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        decoders[dec_name] = NumPyExpressionDecoder.from_safetensors(
            wt_path,
            input_dim=int(cfg["input_dim"]),
            hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
        )
        decoder_paths[dec_name] = {
            "mean_delta_global": str(md_path),
            "config": str(cfg_path),
            "weights": str(wt_path),
        }

    rpe1_genes = tuple(str(g).strip().upper() for g in mean_deltas["rpe1"])
    if rpe1_genes != k562_controls.genes:
        raise ValueError(
            "decoders/rpe1/mean_delta_global.json gene vocabulary does not match "
            "controls_sample['k562']['genes']"
        )

    return {
        "controls_path": str(controls_path),
        "tahoe_controls": tahoe_controls,
        "k562_controls": k562_controls,
        "rpe1_genes": rpe1_genes,
        "kg_sentences": kg_sentences,
        "decoders": decoders,
        "mean_deltas": mean_deltas,
        "decoder_paths": decoder_paths,
    }


def build_rpe1_control_profiles(
    *,
    rpe1_raw_h5ad_path: Path,
    rpe1_norm_h5ad_path: Path,
    gene_metadata_parquet_path: Path,
    rpe1_genes: Sequence[str],
    rpe1_mean_delta_global: Mapping[str, float],
    tahoe_controls: Any,
    k562_controls: Any,
    tahoe_mean_delta_global: Mapping[str, float],
    work_dir: Path,
    n_controls: int = N_REPEATS,
) -> dict[str, Any]:
    """Build authentic non-tumor RPE1 controls (12,496 UMIs) and ``rpe1_renorm`` (1,543 UMIs)."""
    import h5py
    import pyarrow.parquet as pq
    from scipy.stats import spearmanr

    from phenocel.index.alignment import (
        build_gene_alignment_map,
        rank_top_expressed_genes,
        renormalize_k562_to_tahoe,
        verify_source_ordinal_invariance,
    )
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    if not rpe1_raw_h5ad_path.is_file():
        raise FileNotFoundError(f"Missing Replogle RPE1 raw bulk file: {rpe1_raw_h5ad_path}")
    if not rpe1_norm_h5ad_path.is_file():
        raise FileNotFoundError(
            f"Missing Replogle RPE1 normalized bulk file: {rpe1_norm_h5ad_path}"
        )
    if not gene_metadata_parquet_path.is_file():
        raise FileNotFoundError(
            f"Missing Tahoe gene_metadata.parquet: {gene_metadata_parquet_path}"
        )

    # 1. Read Replogle RPE1 raw pseudobulk h5ad (legacy AnnData 0.1.0 safe).
    with h5py.File(rpe1_raw_h5ad_path, "r") as fh:
        x_raw = _read_h5_matrix(fh["X"])
        obs = fh["obs"]
        var = fh["var"]
        obs_labels = _read_anndata_str_column(obs, "gene_transcript")
        if "core_control" not in obs:
            raise ValueError(f"{rpe1_raw_h5ad_path} obs is missing 'core_control'")
        core_ctrl = np.asarray(obs["core_control"][:], dtype=np.bool_)
        if "num_cells_filtered" not in obs:
            raise ValueError(f"{rpe1_raw_h5ad_path} obs is missing 'num_cells_filtered'")
        num_cells_raw = np.asarray(obs["num_cells_filtered"][:], dtype=np.float64)
        var_names = _read_anndata_str_column(var, "gene_name")
        var_ids = _read_anndata_str_column(var, "gene_id")

    n_obs_raw, n_var_raw = x_raw.shape
    if len(obs_labels) != n_obs_raw or len(var_names) != n_var_raw or len(var_ids) != n_var_raw:
        raise ValueError(
            f"Shape mismatch in {rpe1_raw_h5ad_path}: X={x_raw.shape}, "
            f"obs={len(obs_labels)}, var_names={len(var_names)}, var_ids={len(var_ids)}"
        )

    cc_indices = np.flatnonzero(core_ctrl)
    n_core_controls = int(cc_indices.size)
    if n_core_controls < int(n_controls):
        raise ValueError(
            f"Expected at least {n_controls} core_control rows in {rpe1_raw_h5ad_path} "
            f"(got {n_core_controls})"
        )

    x_cc = x_raw[cc_indices]
    if not bool(np.all(np.isfinite(x_cc))):
        raise ValueError("RPE1 core_control expression matrix contains non-finite values")
    if bool(np.any(x_cc < 0.0)):
        raise ValueError(
            f"RPE1 core_control expression matrix has negative values (min={float(x_cc.min())}); "
            "expected raw un-z-scored pseudobulk counts"
        )

    # Filter core_control FIRST before inspecting num_cells_filtered (non-controls may contain NaN).
    ncf_cc = num_cells_raw[cc_indices]
    if not bool(np.all(np.isfinite(ncf_cc))) or bool(np.any(ncf_cc <= 0.0)):
        raise ValueError("RPE1 core_control num_cells_filtered contains non-finite or <=0 values")

    ranked_cc = sorted(
        (
            (int(round(float(ncf_cc[pos]))), str(obs_labels[int(row_idx)]), int(row_idx), int(pos))
            for pos, row_idx in enumerate(cc_indices.tolist())
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    selected = ranked_cc[: int(n_controls)]
    selected_labels = [item[1] for item in selected]
    selected_num_cells = [int(item[0]) for item in selected]
    selected_cc_positions = [int(item[3]) for item in selected]

    # 2. Spearman correlation of mean(X[core_control]) vs rpe1_normalized_bulk_01 var/clean_mean.
    with h5py.File(rpe1_norm_h5ad_path, "r") as fh_norm:
        norm_var = fh_norm["var"]
        norm_var_ids = _read_anndata_str_column(norm_var, "gene_id")
        norm_clean_mean = np.asarray(norm_var["clean_mean"][:], dtype=np.float64)

    mean_raw_cc = np.mean(x_cc, axis=0)
    mean_raw_all = np.mean(x_raw, axis=0)
    if norm_var_ids == var_ids:
        aligned_raw_cc_mean = mean_raw_cc
        aligned_raw_all_mean = mean_raw_all
        aligned_clean_mean = norm_clean_mean
    else:
        norm_id_to_pos = {gid: i for i, gid in enumerate(norm_var_ids)}
        shared_raw_idx: list[int] = []
        shared_norm_idx: list[int] = []
        for i, gid in enumerate(var_ids):
            npos = norm_id_to_pos.get(gid)
            if npos is not None:
                shared_raw_idx.append(i)
                shared_norm_idx.append(npos)
        raw_idx_arr = np.asarray(shared_raw_idx, dtype=np.int64)
        aligned_raw_cc_mean = mean_raw_cc[raw_idx_arr]
        aligned_raw_all_mean = mean_raw_all[raw_idx_arr]
        aligned_clean_mean = norm_clean_mean[np.asarray(shared_norm_idx, dtype=np.int64)]

    cc_clean_mean_spearman = float(spearmanr(aligned_raw_cc_mean, aligned_clean_mean).statistic)
    all_clean_mean_spearman = float(spearmanr(aligned_raw_all_mean, aligned_clean_mean).statistic)
    if not math.isfinite(all_clean_mean_spearman) or all_clean_mean_spearman <= 0.999:
        raise ValueError(
            "RPE1 raw all-obs mean vs normalized clean_mean "
            f"Spearman={all_clean_mean_spearman:.6f} <= 0.999 (audit failure)"
        )
    if not math.isfinite(cc_clean_mean_spearman) or cc_clean_mean_spearman <= 0.98:
        raise ValueError(
            "RPE1 raw core_control mean vs normalized clean_mean "
            f"Spearman={cc_clean_mean_spearman:.6f} <= 0.98 (audit failure)"
        )

    # 3. Map 8,749 var columns -> exact 18,238 protein-coding rpe1_genes (direct + ENSG remap).
    rpe1_gene_list = [str(g).strip().upper() for g in rpe1_genes]
    rpe1_gene_to_idx = {g: i for i, g in enumerate(rpe1_gene_list)}

    gm_table = pq.read_table(
        gene_metadata_parquet_path, columns=["gene_symbol", "ensembl_id"], use_threads=False
    )
    ensg_to_hgnc: dict[str, str] = {}
    for sym_raw, ensg_raw in zip(
        gm_table["gene_symbol"].to_pylist(),
        gm_table["ensembl_id"].to_pylist(),
        strict=True,
    ):
        if sym_raw and ensg_raw:
            ensg_clean = str(ensg_raw).strip().upper().split(".")[0]
            sym_clean = str(sym_raw).strip().upper()
            if ensg_clean and sym_clean:
                ensg_to_hgnc.setdefault(ensg_clean, sym_clean)

    col_to_target: list[tuple[int, int, str]] = []
    target_hit_sources: dict[str, list[str]] = {}
    excluded_examples: list[str] = []
    n_direct_cols = 0
    n_ensg_remapped_cols = 0
    n_excluded_cols = 0
    remapped_examples: list[dict[str, str]] = []

    for j, (raw_sym, raw_ensg) in enumerate(zip(var_names, var_ids, strict=True)):
        sym = raw_sym.strip().upper()
        ensg_clean = raw_ensg.strip().upper().split(".")[0]
        if sym in rpe1_gene_to_idx:
            t_idx = rpe1_gene_to_idx[sym]
            col_to_target.append((j, t_idx, "direct"))
            target_hit_sources.setdefault(sym, []).append(f"{raw_sym}({raw_ensg})")
            n_direct_cols += 1
        else:
            mapped_sym = ensg_to_hgnc.get(ensg_clean)
            if mapped_sym is not None and mapped_sym in rpe1_gene_to_idx:
                t_idx = rpe1_gene_to_idx[mapped_sym]
                col_to_target.append((j, t_idx, "ensg_remapped"))
                target_hit_sources.setdefault(mapped_sym, []).append(f"{raw_sym}({raw_ensg})")
                n_ensg_remapped_cols += 1
                if len(remapped_examples) < 15:
                    remapped_examples.append(
                        {
                            "var_gene_name": raw_sym,
                            "ensembl_id": raw_ensg,
                            "hgnc_target": mapped_sym,
                        }
                    )
            else:
                n_excluded_cols += 1
                if (
                    sym in {"MALAT1", "NEAT1", "XIST"} or len(excluded_examples) < 15
                ) and sym not in excluded_examples:
                    excluded_examples.append(sym or raw_ensg)

    duplicate_isoform_symbols = sorted(
        sym for sym, srcs in target_hit_sources.items() if len(srcs) > 1
    )
    n_unique_mapped_genes = len(target_hit_sources)

    # 4. Build 3 RPE1 native control vectors (12,496.0 UMIs) & 3 rpe1_renorm vectors (1,543.0 UMIs).
    n_rpe1_genes = len(rpe1_gene_list)
    n_tahoe_genes = len(tahoe_controls.genes)
    ctrl_matrix = np.zeros((int(n_controls), n_rpe1_genes), dtype=np.float32)
    baseline_matrix = np.zeros((int(n_controls), n_rpe1_genes), dtype=np.float32)
    renorm_ctrl_matrix = np.zeros((int(n_controls), n_tahoe_genes), dtype=np.float32)
    renorm_baseline_matrix = np.zeros((int(n_controls), n_tahoe_genes), dtype=np.float32)

    rpe1_to_tahoe_align = build_gene_alignment_map(rpe1_gene_list, tahoe_controls.genes)
    native_umi_sums: list[float] = []
    renorm_umi_sums: list[float] = []
    raw_count_sums_mapped: list[float] = []
    raw_count_sums_total: list[float] = []
    renorm_ordinal_passed = 0

    for c_i, cc_pos in enumerate(selected_cc_positions):
        row_raw = x_cc[cc_pos]
        raw_count_sums_total.append(float(row_raw.sum()))

        mapped_counts = np.zeros(n_rpe1_genes, dtype=np.float64)
        for src_col, dst_idx, _kind in col_to_target:
            mapped_counts[dst_idx] += float(row_raw[src_col])
        mapped_sum = float(mapped_counts.sum())
        if not math.isfinite(mapped_sum) or mapped_sum <= 0.0:
            raise ValueError(f"RPE1 control {c_i} mapped count sum is invalid ({mapped_sum!r})")
        raw_count_sums_mapped.append(mapped_sum)

        scaled_umi = mapped_counts * (RPE1_TARGET_UMI / mapped_sum)
        ctrl_vec = np.log1p(scaled_umi).astype(np.float32)
        actual_umi = float(np.expm1(ctrl_vec.astype(np.float64)).sum())
        if abs(actual_umi - RPE1_TARGET_UMI) > 0.05:
            raise ValueError(
                f"RPE1 control {c_i} UMI sum mismatch: got {actual_umi:.4f}, "
                f"expected {RPE1_TARGET_UMI}"
            )
        native_umi_sums.append(actual_umi)

        base_vec = compute_mean_shift_baseline(ctrl_vec, rpe1_gene_list, rpe1_mean_delta_global)
        ctrl_matrix[c_i] = ctrl_vec
        baseline_matrix[c_i] = base_vec

        renorm_vec = renormalize_k562_to_tahoe(
            ctrl_vec, rpe1_gene_list, tahoe_controls.genes, alignment=rpe1_to_tahoe_align
        )
        if not verify_source_ordinal_invariance(
            ctrl_vec,
            rpe1_gene_list,
            renorm_vec,
            tahoe_controls.genes,
            top_k=1000,
            alignment=rpe1_to_tahoe_align,
        ):
            raise RuntimeError(
                f"RPE1 -> Tahoe Source: top-1000 ordinal invariance FAILED for control {c_i}"
            )
        renorm_ordinal_passed += 1
        renorm_umi = float(np.expm1(renorm_vec.astype(np.float64)).sum())
        if abs(renorm_umi - TAHOE_TARGET_UMI) > 0.05:
            raise ValueError(
                f"RPE1 renorm control {c_i} UMI sum mismatch: got {renorm_umi:.4f}, "
                f"expected {TAHOE_TARGET_UMI}"
            )
        renorm_umi_sums.append(renorm_umi)

        renorm_base = compute_mean_shift_baseline(
            renorm_vec, tahoe_controls.genes, tahoe_mean_delta_global
        )
        renorm_ctrl_matrix[c_i] = renorm_vec
        renorm_baseline_matrix[c_i] = renorm_base

    # 5. Lineage marker & top-1000 Source: overlap audit.
    audit_markers = ("VIM", "FN1", "EGFR", "HBG2", "HBA1", "MYC", "KRT7", "BCR", "ABL1")
    marker_stats: dict[str, dict[str, Any]] = {}
    for mk in audit_markers:
        idx_m = rpe1_gene_to_idx.get(mk)
        if idx_m is None:
            marker_stats[mk] = {"in_vocab": False, "mean_log1p": None, "per_cell": []}
            continue
        vals = [float(ctrl_matrix[c_i, idx_m]) for c_i in range(int(n_controls))]
        marker_stats[mk] = {
            "in_vocab": True,
            "mean_log1p": float(np.mean(vals)),
            "per_cell": vals,
        }

    for pos_mk in ("VIM", "FN1", "EGFR"):
        if not marker_stats[pos_mk]["in_vocab"] or marker_stats[pos_mk]["mean_log1p"] <= 0.0:
            raise ValueError(
                f"RPE1 lineage audit failed: expected {pos_mk} > 0, got {marker_stats[pos_mk]}"
            )
    for zero_mk in ("HBG2", "HBA1"):
        if marker_stats[zero_mk]["in_vocab"] and marker_stats[zero_mk]["mean_log1p"] != 0.0:
            raise ValueError(
                f"RPE1 lineage audit failed: expected {zero_mk} == 0, got {marker_stats[zero_mk]}"
            )

    rpe1_top1000 = set(rank_top_expressed_genes(ctrl_matrix[0], rpe1_gene_list, k=1000))
    k562_top1000 = set(
        rank_top_expressed_genes(k562_controls.expression_matrix[0], k562_controls.genes, k=1000)
    )
    tahoe_top1000 = set(
        rank_top_expressed_genes(tahoe_controls.expression_matrix[0], tahoe_controls.genes, k=1000)
    )

    def _overlap_stats(a: set[str], b: set[str]) -> dict[str, float | int]:
        inter = len(a & b)
        union = len(a | b)
        return {
            "intersection": int(inter),
            "union": int(union),
            "jaccard": float(inter / union) if union > 0 else 0.0,
        }

    # 6. Persist compact rpe1_controls.npz for reproducible offline Stage 5 analysis.
    work_dir.mkdir(parents=True, exist_ok=True)
    npz_path = work_dir / "rpe1_controls.npz"
    np.savez_compressed(
        npz_path,
        ctrl_matrix=ctrl_matrix,
        baseline_matrix=baseline_matrix,
        selected_core_control_labels=np.asarray(selected_labels, dtype=str),
        selected_num_cells=np.asarray(selected_num_cells, dtype=np.int64),
        renorm_ctrl_matrix=renorm_ctrl_matrix,
        renorm_baseline_matrix=renorm_baseline_matrix,
        rpe1_genes=np.asarray(rpe1_gene_list, dtype=str),
    )

    audit: dict[str, Any] = {
        "rpe1_raw_bulk_path": str(rpe1_raw_h5ad_path),
        "rpe1_raw_bulk_md5": _compute_file_md5(rpe1_raw_h5ad_path),
        "n_obs_raw": int(n_obs_raw),
        "n_var_raw": int(n_var_raw),
        "n_core_controls_total": int(n_core_controls),
        "core_control_all_finite_nonnegative": True,
        "selected_core_control_labels": selected_labels,
        "selected_num_cells_filtered": selected_num_cells,
        "raw_core_control_mean_vs_clean_mean_spearman": float(cc_clean_mean_spearman),
        "raw_all_obs_mean_vs_clean_mean_spearman": float(all_clean_mean_spearman),
        "n_direct_hgnc_cols": int(n_direct_cols),
        "n_ensg_remapped_cols": int(n_ensg_remapped_cols),
        "n_excluded_non_protein_coding_cols": int(n_excluded_cols),
        "n_unique_mapped_genes": int(n_unique_mapped_genes),
        "n_target_rpe1_vocab": int(n_rpe1_genes),
        "duplicate_isoform_symbols_summed": duplicate_isoform_symbols,
        "ensg_remapped_examples": remapped_examples,
        "excluded_examples": excluded_examples,
        "raw_mapped_umi_fraction_per_cell": [
            float(m / t) if t > 0.0 else 0.0
            for m, t in zip(raw_count_sums_mapped, raw_count_sums_total, strict=True)
        ],
        "native_target_umi": float(RPE1_TARGET_UMI),
        "native_actual_umi_sums": native_umi_sums,
        "renorm_target_umi": float(TAHOE_TARGET_UMI),
        "renorm_actual_umi_sums": renorm_umi_sums,
        "renorm_ordinal_invariance_passed": int(renorm_ordinal_passed),
        "renorm_ordinal_invariance_total": int(n_controls),
        "lineage_markers_log1p": marker_stats,
        "top1000_source_overlap_cell0": {
            "rpe1_vs_k562": _overlap_stats(rpe1_top1000, k562_top1000),
            "rpe1_vs_tahoe": _overlap_stats(rpe1_top1000, tahoe_top1000),
            "k562_vs_tahoe": _overlap_stats(k562_top1000, tahoe_top1000),
        },
        "rpe1_controls_npz_path": str(npz_path),
        "rpe1_controls_npz_bytes": int(npz_path.stat().st_size),
    }

    return {
        "ctrl_matrix": ctrl_matrix,
        "baseline_matrix": baseline_matrix,
        "renorm_ctrl_matrix": renorm_ctrl_matrix,
        "renorm_baseline_matrix": renorm_baseline_matrix,
        "selected_core_control_labels": selected_labels,
        "selected_num_cells": selected_num_cells,
        "rpe1_controls_npz_path": npz_path,
        "audit": audit,
    }


def _resolve_tahoe_bijection_for_drugs(
    *,
    indices_root: Path,
    catalog_drugs_path: Path,
    v2_cache: Path,
    offline: bool,
) -> dict[str, str]:
    """Compute exact ``perturbation_id -> tahoe_drug_name`` map via ``run_v2_gates_cpu``."""
    import pyarrow.parquet as pq

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import run_s3c_external_benchmarks as s3c
    import run_v2_gates_cpu as v2cpu

    from phenocel.index import ContextIndex

    if (indices_root / "tahoe_solid" / "manifest.json").is_file():
        tahoe_dir = indices_root / "tahoe_solid"
    elif (indices_root / "v0.1" / "tahoe_solid" / "manifest.json").is_file():
        tahoe_dir = indices_root / "v0.1" / "tahoe_solid"
    else:
        raise FileNotFoundError(
            f"Could not locate tahoe_solid manifest under {indices_root} or {indices_root / 'v0.1'}"
        )

    meta_paths = v2cpu.ensure_tahoe_metadata_cache(v2_cache, offline=offline)
    drug_rows_tahoe = pq.read_table(meta_paths["drug_metadata"], use_threads=False).to_pylist()
    tahoe_chem, n_smi, n_prs = v2cpu.extract_tahoe_drug_chemistry(drug_rows_tahoe)
    broad_info = s3c.load_catalog_broad_info(catalog_drugs_path)

    with ContextIndex.from_dir(tahoe_dir, expected_context_id="tahoe_solid") as tahoe_idx:
        tahoe_ext = s3c.load_extended_metadata(tahoe_idx)
        bijection = v2cpu.build_v01_to_tahoe_bijection(
            tahoe_idx,
            tahoe_ext,
            broad_info,
            tahoe_chem,
            n_tahoe_with_smiles=n_smi,
            n_tahoe_rdkit_parsed=n_prs,
        )
    return dict(bijection.pid_to_tahoe)


# ---------------------------------------------------------------------------
# Stage 1: --stage plan (CPU, $0, Zero-Modal, optional --offline)
# ---------------------------------------------------------------------------


def plan_v2_gpu_gates(
    *,
    work_dir: Path = DEFAULT_WORK_DIR,
    v2_cache: Path = DEFAULT_V2_CACHE,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    indices_root: Path = DEFAULT_INDICES_ROOT,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Build authentic RPE1 controls, 699-task manifest, 6-task smoke panel, and SHA-256 audit."""
    import pyarrow.parquet as pq

    from phenocel.index.alignment import build_gene_alignment_map
    from phenocel.inference.prompt_builder import (
        PromptBuilder,
        compute_mean_shift_baseline,
        compute_prompt_sha256,
        format_top_genes,
        wrap_gemma4_turn,
    )
    from phenocel.schemas import PerturbationSpec

    # 1. Load CellGemma assets + ensure Replogle RPE1 raw bulk h5ad (MD5-verified).
    assets = load_cellgemma_assets_v2(artifacts_dir=artifacts_dir, offline=offline)
    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    rpe1_genes: tuple[str, ...] = assets["rpe1_genes"]
    kg_all: dict[str, str] = assets["kg_sentences"]
    mean_deltas: dict[str, dict[str, float]] = assets["mean_deltas"]

    rep_dir = v2_cache / "replogle"
    rpe1_raw_path = _download_or_require_file(
        RPE1_RAW_BULK_URL,
        rep_dir / RPE1_RAW_BULK_FILENAME,
        offline=offline,
        expected_md5=RPE1_RAW_BULK_MD5,
        label=f"Replogle 2022 {RPE1_RAW_BULK_FILENAME}",
    )
    rpe1_norm_path = rep_dir / RPE1_NORM_BULK_FILENAME
    gene_meta_path = v2_cache / "tahoe_meta" / "gene_metadata.parquet"
    catalog_drugs_path = catalog_dir / "catalog_drugs_v0.1.parquet"
    if not catalog_drugs_path.is_file():
        raise FileNotFoundError(f"Curated drugs catalog not found: {catalog_drugs_path}")

    # 2. Build authentic non-tumor RPE1 control profiles + rpe1_renorm.
    rpe1_profiles = build_rpe1_control_profiles(
        rpe1_raw_h5ad_path=rpe1_raw_path,
        rpe1_norm_h5ad_path=rpe1_norm_path,
        gene_metadata_parquet_path=gene_meta_path,
        rpe1_genes=rpe1_genes,
        rpe1_mean_delta_global=mean_deltas["rpe1"],
        tahoe_controls=tahoe_ds,
        k562_controls=k562_ds,
        tahoe_mean_delta_global=mean_deltas["tahoe"],
        work_dir=work_dir,
        n_controls=N_REPEATS,
    )

    # 3. Resolve curated drugs catalog & Tahoe-100M exact bijection.
    drugs_rows = pq.read_table(catalog_drugs_path, use_threads=False).to_pylist()
    drug_by_key: dict[str, dict[str, Any]] = {}
    for row in drugs_rows:
        for field in ("broad_pert_iname", "drug_name", "benchmark_alias"):
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                drug_by_key.setdefault(val.strip().lower(), dict(row))

    pid_to_tahoe = _resolve_tahoe_bijection_for_drugs(
        indices_root=indices_root,
        catalog_drugs_path=catalog_drugs_path,
        v2_cache=v2_cache,
        offline=offline,
    )

    drug_stratum_map: dict[str, str] = {}
    for stratum_name, d_tuple in GATE_C_DRUG_STRATA.items():
        for d_key in d_tuple:
            drug_stratum_map[d_key.lower()] = stratum_name

    def _resolve_drug(key: str, *, require_tahoe_match: bool = True) -> dict[str, Any]:
        norm = key.strip().lower()
        if norm not in drug_by_key:
            raise KeyError(f"Panel drug {key!r} not found in {catalog_drugs_path}")
        row = drug_by_key[norm]
        pid = str(row["perturbation_id"])
        tahoe_name = pid_to_tahoe.get(pid)
        if require_tahoe_match and not tahoe_name:
            raise KeyError(
                f"Panel drug {key!r} ({pid}) has no 1:1 Tahoe-100M bijection match"
            )
        return {
            "panel_key": norm,
            "perturbation_id": pid,
            "drug_name": str(row["drug_name"]).strip(),
            "smiles": str(row["smiles_canonical"]).strip(),
            "moa": None if row.get("moa") is None else str(row["moa"]).strip(),
            "clinical_phase": (
                None if row.get("clinical_phase") is None else str(row["clinical_phase"]).strip()
            ),
            "tahoe_drug_name": tahoe_name,
            "drug_stratum": drug_stratum_map.get(norm, "other"),
        }

    # 4. Build cell templates & kg_sentences subset (30 genes only -> compact templates.json).
    alignment_k562_tahoe = build_gene_alignment_map(k562_ds.genes, tahoe_ds.genes)
    cell_indices = (0, 1, 2)

    cell_templates: dict[str, dict[str, str]] = {}
    ctrl_base_by_template: dict[str, tuple[np.ndarray, np.ndarray, tuple[str, ...]]] = {}

    for c_idx in cell_indices:
        # Tahoe native
        t_ctrl = tahoe_ds.expression_matrix[c_idx]
        t_base = compute_mean_shift_baseline(t_ctrl, tahoe_ds.genes, mean_deltas["tahoe"])
        t_key = f"tahoe_native_{c_idx}"
        cell_templates[t_key] = {
            "source_genes": format_top_genes(t_ctrl, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(t_base, tahoe_ds.genes, k=1000),
        }
        ctrl_base_by_template[t_key] = (t_ctrl, t_base, tuple(tahoe_ds.genes))

        # K562 native CRISPRi
        k_ctrl = k562_ds.expression_matrix[c_idx]
        k_base = compute_mean_shift_baseline(k_ctrl, k562_ds.genes, mean_deltas["k562"])
        k_key = f"k562_crispr_{c_idx}"
        cell_templates[k_key] = {
            "source_genes": format_top_genes(k_ctrl, k562_ds.genes, k=1000),
            "baseline_genes": format_top_genes(k_base, k562_ds.genes, k=1000),
        }
        ctrl_base_by_template[k_key] = (k_ctrl, k_base, tuple(k562_ds.genes))

        # RPE1 native CRISPRi (authentic Replogle core_control @ 12,496 UMIs)
        r_ctrl = rpe1_profiles["ctrl_matrix"][c_idx]
        r_base = rpe1_profiles["baseline_matrix"][c_idx]
        r_key = f"rpe1_crispr_{c_idx}"
        cell_templates[r_key] = {
            "source_genes": format_top_genes(r_ctrl, rpe1_genes, k=1000),
            "baseline_genes": format_top_genes(r_base, rpe1_genes, k=1000),
        }
        ctrl_base_by_template[r_key] = (r_ctrl, r_base, rpe1_genes)

        # RPE1 renorm Stage-1-only drug probe (12,496 -> 1,543 UMIs + tahoe mean_delta_global)
        rr_ctrl = rpe1_profiles["renorm_ctrl_matrix"][c_idx]
        rr_base = rpe1_profiles["renorm_baseline_matrix"][c_idx]
        rr_key = f"rpe1_renorm_{c_idx}"
        cell_templates[rr_key] = {
            "source_genes": format_top_genes(rr_ctrl, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(rr_base, tahoe_ds.genes, k=1000),
        }
        ctrl_base_by_template[rr_key] = (rr_ctrl, rr_base, tuple(tahoe_ds.genes))

    # Subset kg_sentences strictly to all panel CRISPRi genes (30 genes).
    panel_genes_set = {g for g, _ in GATE_B1_GENES_WITH_PATHWAY}
    for ga, gb, _cat, _rev in GATE_B2A_DUAL_CRISPR_PAIRS:
        panel_genes_set.add(ga)
        panel_genes_set.add(gb)

    kg_subset: dict[str, str] = {}
    for gene in sorted(panel_genes_set):
        if gene not in kg_all:
            raise KeyError(f"Panel CRISPRi gene {gene!r} missing from kg_sentences.json")
        sent = str(kg_all[gene]).strip()
        if not sent or sent.upper() == gene:
            raise ValueError(f"Panel CRISPRi gene {gene!r} has invalid bare/blank kg_sentence")
        kg_subset[gene] = kg_all[gene]

    templates_payload: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "preamble": PREAMBLE,
        "cell_indices": list(cell_indices),
        "rpe1_selected_core_controls": list(rpe1_profiles["selected_core_control_labels"]),
        "cell_templates": cell_templates,
        "kg_sentences": kg_subset,
        "gene_vocabs": {
            "tahoe": " ".join(tahoe_ds.genes),
            "k562": " ".join(k562_ds.genes),
            "rpe1": " ".join(rpe1_genes),
            "shared_18127": " ".join(alignment_k562_tahoe.shared_genes),
        },
    }

    pb = PromptBuilder(kg_sentences=kg_subset)
    tasks: list[dict[str, Any]] = []
    n_verified_pb = 0
    n_verified_fmt_override = 0
    max_prompt_words = 0

    def _finalize_and_verify_task(
        task: dict[str, Any],
        *,
        spec: PerturbationSpec | None,
    ) -> dict[str, Any]:
        nonlocal n_verified_pb, n_verified_fmt_override, max_prompt_words
        tkey = str(task["template_key"])
        ctrl_arr, base_arr, genes_tup = ctrl_base_by_template[tkey]

        if spec is not None:
            expected_prompt, expected_sha = pb.build_with_hash(spec, genes_tup, ctrl_arr, base_arr)
            task["prompt_sha256"] = expected_sha
            reconstructed = reconstruct_turn_prompt(task, templates_payload, verify_sha256=True)
            if reconstructed != expected_prompt:
                raise AssertionError(
                    f"1:1 PromptBuilder parity failed for task {task['task_id']!r}"
                )
            n_verified_pb += 1
        else:
            # Explicit "5.0 uM" format control branch verified directly via wrap_gemma4_turn.
            override_str = str(task["concentration_str_override"])
            pert_text = (
                f"Drug name: {task['drug_name']}\n"
                f"Drug SMILES: {task['smiles']}\n"
                f"Concentration: {override_str}"
            )
            tpl = cell_templates[tkey]
            body = (
                f"{PREAMBLE}\n\n"
                f"{pert_text}\n\n"
                f"Source: {tpl['source_genes']}\n\n"
                f"Mean Global prediction: {tpl['baseline_genes']}\n"
                "Target: "
            )
            expected_prompt = wrap_gemma4_turn(body)
            expected_sha = compute_prompt_sha256(expected_prompt)
            if f"\nConcentration: {override_str}\n" not in expected_prompt:
                raise AssertionError(
                    f"Format control override {override_str!r} missing from prompt "
                    f"{task['task_id']!r}"
                )
            task["prompt_sha256"] = expected_sha
            reconstructed = reconstruct_turn_prompt(task, templates_payload, verify_sha256=True)
            if reconstructed != expected_prompt:
                raise AssertionError(
                    f"Format control wrap_gemma4_turn parity failed for {task['task_id']!r}"
                )
            n_verified_fmt_override += 1

        task["seed"] = compute_task_seed(str(task["task_id"]), str(task["prompt_sha256"]))
        w_cnt = len(expected_prompt.split())
        if w_cnt > max_prompt_words:
            max_prompt_words = w_cnt
        return task

    # ------------------------------------------------------------------
    # Gate B1: 30 genes x 2 contexts (rpe1_non_tumor + k562_aligned) x 3 repeats = 180 tasks
    # ------------------------------------------------------------------
    for gene, pathway in GATE_B1_GENES_WITH_PATHWAY:
        for exp_ctx, branch, dec_name, subgate in (
            ("rpe1_non_tumor", "rpe1_crispr", "rpe1", "b1_rpe1_crispr"),
            ("k562_aligned", "k562_crispr", "k562", "b1_k562_crispr"),
        ):
            spec = PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name=dec_name,  # type: ignore[arg-type]
                gene_symbol=gene,
            )
            for rep_idx, c_idx in enumerate(cell_indices):
                tkey = f"{branch}_{c_idx}"
                task: dict[str, Any] = {
                    "task_id": f"{subgate}|{gene}|r{rep_idx}",
                    "gate": "gate_b1",
                    "subgate": subgate,
                    "experiment_context": exp_ctx,
                    "branch": branch,
                    "decoder_name": dec_name,
                    "perturbation_id": f"crispr_{gene}",
                    "name": gene,
                    "modality": "crispr_knockdown",
                    "gene_symbol": gene,
                    "pathway": pathway,
                    "repeat_idx": int(rep_idx),
                    "cell_idx": int(c_idx),
                    "template_key": tkey,
                    "template_group": tkey,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
                tasks.append(_finalize_and_verify_task(task, spec=spec))

    # ------------------------------------------------------------------
    # Gate B1-secondary: 10 drugs @ 0.5 uM on rpe1_renorm (Stage-1-only!) x 3 repeats = 30 tasks
    # ------------------------------------------------------------------
    for drug_key in GATE_B1_SECONDARY_RPE1_DRUGS:
        dinfo = _resolve_drug(drug_key, require_tahoe_match=True)
        spec = PerturbationSpec(
            modality="small_molecule",
            context_id="tahoe_solid",
            decoder_name="tahoe",
            drug_name=dinfo["drug_name"],
            smiles=dinfo["smiles"],
            concentration_um=0.5,
        )
        for rep_idx, c_idx in enumerate(cell_indices):
            tkey = f"rpe1_renorm_{c_idx}"
            task = {
                "task_id": f"b1_rpe1_drug_s1|{dinfo['panel_key']}|r{rep_idx}",
                "gate": "gate_b1",
                "subgate": "b1_rpe1_drug_stage1_only",
                "experiment_context": "rpe1_drug_stage1_only",
                "branch": "rpe1_renorm",
                "decoder_name": "none_stage1_only",
                "perturbation_id": dinfo["perturbation_id"],
                "name": dinfo["drug_name"],
                "panel_key": dinfo["panel_key"],
                "modality": "small_molecule",
                "drug_name": dinfo["drug_name"],
                "smiles": dinfo["smiles"],
                "concentration_um": 0.5,
                "tahoe_drug_name": dinfo["tahoe_drug_name"],
                "drug_stratum": dinfo["drug_stratum"],
                "moa": dinfo["moa"],
                "clinical_phase": dinfo["clinical_phase"],
                "repeat_idx": int(rep_idx),
                "cell_idx": int(c_idx),
                "template_key": tkey,
                "template_group": tkey,
                "max_new_tokens": MAX_NEW_TOKENS,
            }
            tasks.append(_finalize_and_verify_task(task, spec=spec))

    # ------------------------------------------------------------------
    # Gate B2a: Dual-CRISPRi in K562 (12 forward + 6 reverse) x 3 repeats = 54 tasks
    # ------------------------------------------------------------------
    for gene_a, gene_b, category, test_reverse in GATE_B2A_DUAL_CRISPR_PAIRS:
        pair_id = f"{gene_a}__{gene_b}"
        orderings: list[tuple[str, str, str, str]] = [
            ("forward", "b2a_dual_crispr_forward", gene_a, gene_b)
        ]
        if test_reverse:
            orderings.append(("reverse", "b2a_dual_crispr_reverse", gene_b, gene_a))

        for order_lbl, subgate, first_g, second_g in orderings:
            spec = PerturbationSpec(
                modality="combinatorial",
                context_id="k562_aligned",
                decoder_name="k562",
                components=[
                    PerturbationSpec(
                        modality="crispr_knockdown",
                        context_id="k562_aligned",
                        decoder_name="k562",
                        gene_symbol=first_g,
                    ),
                    PerturbationSpec(
                        modality="crispr_knockdown",
                        context_id="k562_aligned",
                        decoder_name="k562",
                        gene_symbol=second_g,
                    ),
                ],
            )
            for rep_idx, c_idx in enumerate(cell_indices):
                tkey = f"k562_crispr_{c_idx}"
                task = {
                    "task_id": f"{subgate}|{first_g}__{second_g}|r{rep_idx}",
                    "gate": "gate_b2a",
                    "subgate": subgate,
                    "experiment_context": "k562_aligned",
                    "branch": "k562_crispr",
                    "decoder_name": "k562",
                    "perturbation_id": f"combo_crispr_{first_g}__{second_g}",
                    "name": f"{first_g} + {second_g}",
                    "modality": "combinatorial",
                    "pair_id": pair_id,
                    "pair_category": category,
                    "pair_order": order_lbl,
                    "test_reverse": bool(test_reverse),
                    "components": [
                        {"modality": "crispr_knockdown", "gene_symbol": first_g},
                        {"modality": "crispr_knockdown", "gene_symbol": second_g},
                    ],
                    "repeat_idx": int(rep_idx),
                    "cell_idx": int(c_idx),
                    "template_key": tkey,
                    "template_group": tkey,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
                tasks.append(_finalize_and_verify_task(task, spec=spec))

    # ------------------------------------------------------------------
    # Gate B2b: Dual-Drug in Tahoe @ 0.5 uM (10 forward + 5 reverse) x 3 repeats = 45 tasks
    # ------------------------------------------------------------------
    for drug_a_key, drug_b_key, category, test_reverse in GATE_B2B_DUAL_DRUG_PAIRS:
        da = _resolve_drug(drug_a_key, require_tahoe_match=True)
        db = _resolve_drug(drug_b_key, require_tahoe_match=True)
        pair_id = f"{da['panel_key']}__{db['panel_key']}"
        orderings_d: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = [
            ("forward", "b2b_dual_drug_forward", da, db)
        ]
        if test_reverse:
            orderings_d.append(("reverse", "b2b_dual_drug_reverse", db, da))

        for order_lbl, subgate, first_d, second_d in orderings_d:
            spec = PerturbationSpec(
                modality="combinatorial",
                context_id="tahoe_solid",
                decoder_name="tahoe",
                components=[
                    PerturbationSpec(
                        modality="small_molecule",
                        context_id="tahoe_solid",
                        decoder_name="tahoe",
                        drug_name=first_d["drug_name"],
                        smiles=first_d["smiles"],
                        concentration_um=0.5,
                    ),
                    PerturbationSpec(
                        modality="small_molecule",
                        context_id="tahoe_solid",
                        decoder_name="tahoe",
                        drug_name=second_d["drug_name"],
                        smiles=second_d["smiles"],
                        concentration_um=0.5,
                    ),
                ],
            )
            for rep_idx, c_idx in enumerate(cell_indices):
                tkey = f"tahoe_native_{c_idx}"
                task = {
                    "task_id": (
                        f"{subgate}|{first_d['panel_key']}__{second_d['panel_key']}|r{rep_idx}"
                    ),
                    "gate": "gate_b2b",
                    "subgate": subgate,
                    "experiment_context": "tahoe_solid",
                    "branch": "tahoe_native",
                    "decoder_name": "tahoe",
                    "perturbation_id": (
                        f"combo_drug_{first_d['panel_key']}__{second_d['panel_key']}"
                    ),
                    "name": f"{first_d['drug_name']} + {second_d['drug_name']}",
                    "modality": "combinatorial",
                    "pair_id": pair_id,
                    "pair_category": category,
                    "pair_order": order_lbl,
                    "test_reverse": bool(test_reverse),
                    "components": [
                        {
                            "modality": "small_molecule",
                            "perturbation_id": first_d["perturbation_id"],
                            "panel_key": first_d["panel_key"],
                            "drug_name": first_d["drug_name"],
                            "smiles": first_d["smiles"],
                            "concentration_um": 0.5,
                            "tahoe_drug_name": first_d["tahoe_drug_name"],
                        },
                        {
                            "modality": "small_molecule",
                            "perturbation_id": second_d["perturbation_id"],
                            "panel_key": second_d["panel_key"],
                            "drug_name": second_d["drug_name"],
                            "smiles": second_d["smiles"],
                            "concentration_um": 0.5,
                            "tahoe_drug_name": second_d["tahoe_drug_name"],
                        },
                    ],
                    "repeat_idx": int(rep_idx),
                    "cell_idx": int(c_idx),
                    "template_key": tkey,
                    "template_group": tkey,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
                tasks.append(_finalize_and_verify_task(task, spec=spec))

    # ------------------------------------------------------------------
    # Gate C: 40 drugs x 3 doses [0.05, 0.5, 5.0] x 3 repeats = 360 tasks
    # ------------------------------------------------------------------
    dose_5_sha_by_drug_rep: dict[tuple[str, int], str] = {}
    for stratum_name, d_tuple in GATE_C_DRUG_STRATA.items():
        for drug_key in d_tuple:
            dinfo = _resolve_drug(drug_key, require_tahoe_match=True)
            for dose_um in GATE_C_DOSES_UM:
                dose_tag = str(dose_um).replace(".", "_")
                subgate = f"c_dose_{dose_tag}_uM"
                spec = PerturbationSpec(
                    modality="small_molecule",
                    context_id="tahoe_solid",
                    decoder_name="tahoe",
                    drug_name=dinfo["drug_name"],
                    smiles=dinfo["smiles"],
                    concentration_um=float(dose_um),
                )
                for rep_idx, c_idx in enumerate(cell_indices):
                    tkey = f"tahoe_native_{c_idx}"
                    task = {
                        "task_id": f"{subgate}|{dinfo['panel_key']}|r{rep_idx}",
                        "gate": "gate_c",
                        "subgate": subgate,
                        "experiment_context": "tahoe_solid",
                        "branch": "tahoe_native",
                        "decoder_name": "tahoe",
                        "perturbation_id": dinfo["perturbation_id"],
                        "name": dinfo["drug_name"],
                        "panel_key": dinfo["panel_key"],
                        "modality": "small_molecule",
                        "drug_name": dinfo["drug_name"],
                        "smiles": dinfo["smiles"],
                        "concentration_um": float(dose_um),
                        "concentration_label": format_concentration_um_pure(float(dose_um)),
                        "tahoe_drug_name": dinfo["tahoe_drug_name"],
                        "drug_stratum": stratum_name,
                        "moa": dinfo["moa"],
                        "clinical_phase": dinfo["clinical_phase"],
                        "repeat_idx": int(rep_idx),
                        "cell_idx": int(c_idx),
                        "template_key": tkey,
                        "template_group": tkey,
                        "max_new_tokens": MAX_NEW_TOKENS,
                    }
                    finalized = _finalize_and_verify_task(task, spec=spec)
                    tasks.append(finalized)
                    if math.isclose(dose_um, 5.0):
                        dose_5_sha_by_drug_rep[(dinfo["panel_key"], rep_idx)] = str(
                            finalized["prompt_sha256"]
                        )

    # ------------------------------------------------------------------
    # Gate C Format Control: 10 drugs @ "5.0 uM" x 3 repeats = 30 tasks
    # ------------------------------------------------------------------
    for drug_key in GATE_C_FORMAT_CONTROL_DRUGS:
        dinfo = _resolve_drug(drug_key, require_tahoe_match=True)
        for rep_idx, c_idx in enumerate(cell_indices):
            tkey = f"tahoe_native_{c_idx}"
            task = {
                "task_id": f"c_format_control_5_0_uM|{dinfo['panel_key']}|r{rep_idx}",
                "gate": "gate_c",
                "subgate": "c_format_control_5_0_uM",
                "experiment_context": "tahoe_solid",
                "branch": "tahoe_native",
                "decoder_name": "tahoe",
                "perturbation_id": dinfo["perturbation_id"],
                "name": dinfo["drug_name"],
                "panel_key": dinfo["panel_key"],
                "modality": "small_molecule",
                "drug_name": dinfo["drug_name"],
                "smiles": dinfo["smiles"],
                "concentration_um": 5.0,
                "concentration_str_override": "5.0 uM",
                "concentration_label": "5.0 uM",
                "tahoe_drug_name": dinfo["tahoe_drug_name"],
                "drug_stratum": dinfo["drug_stratum"],
                "moa": dinfo["moa"],
                "clinical_phase": dinfo["clinical_phase"],
                "repeat_idx": int(rep_idx),
                "cell_idx": int(c_idx),
                "template_key": tkey,
                "template_group": tkey,
                "max_new_tokens": MAX_NEW_TOKENS,
            }
            finalized = _finalize_and_verify_task(task, spec=None)
            ref_5_sha = dose_5_sha_by_drug_rep.get((dinfo["panel_key"], rep_idx))
            if ref_5_sha == finalized["prompt_sha256"]:
                raise AssertionError(
                    f"Format control '5.0 uM' collided with '5 uM' SHA-256 for {dinfo['panel_key']}"
                )
            tasks.append(finalized)

    # 5. Global uniqueness assertions & exact task count checks (699 tasks total).
    if len(tasks) != 699:
        raise AssertionError(f"Expected exactly 699 tasks, built {len(tasks)}")
    if n_verified_pb != 669 or n_verified_fmt_override != 30:
        raise AssertionError(
            f"SHA-256 parity count mismatch: pb={n_verified_pb} (expected 669), "
            f"fmt_override={n_verified_fmt_override} (expected 30)"
        )

    task_ids = [str(t["task_id"]) for t in tasks]
    prompt_hashes = [str(t["prompt_sha256"]) for t in tasks]
    if len(set(task_ids)) != len(tasks):
        raise AssertionError("Duplicate task_id detected in manifest")
    if len(set(prompt_hashes)) != len(tasks):
        raise AssertionError("Duplicate prompt_sha256 detected in manifest")

    # Sort deterministically by (template_group, task_id) to maximize vLLM prefix-cache hits.
    tasks.sort(key=lambda t: (str(t["template_group"]), str(t["task_id"])))
    task_by_id = {str(t["task_id"]): t for t in tasks}

    # 6. Build exact 6-task smoke panel (repeat_idx=0, cell_idx=0, 1 per new modality/branch).
    smoke_task_ids: tuple[tuple[str, str], ...] = (
        ("rpe1_crispr", "b1_rpe1_crispr|PSMB5|r0"),
        ("rpe1_drug_s1", "b1_rpe1_drug_s1|bortezomib|r0"),
        ("k562_dual_crispr", "b2a_dual_crispr_forward|PSMB5__MTOR|r0"),
        ("tahoe_dual_drug", "b2b_dual_drug_forward|dabrafenib__trametinib|r0"),
        ("tahoe_dose_005", "c_dose_0_05_uM|belinostat|r0"),
        ("tahoe_dose_5_fmt", "c_format_control_5_0_uM|belinostat|r0"),
    )
    smoke_tasks: list[dict[str, Any]] = []
    for smoke_label, tid in smoke_task_ids:
        if tid not in task_by_id:
            raise KeyError(f"Smoke task_id {tid!r} ({smoke_label}) not found in manifest")
        st = dict(task_by_id[tid])
        st["smoke_label"] = smoke_label
        reconstruct_turn_prompt(st, templates_payload, verify_sha256=True)
        smoke_tasks.append(st)

    # 7. Write manifests cleanly with LF line endings.
    manifests_dir = work_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    templates_path = manifests_dir / "templates.json"
    manifest_path = manifests_dir / "manifest.json"
    smoke_path = manifests_dir / "smoke_tasks.json"
    plan_summary_path = manifests_dir / "plan_summary.json"
    plan_summary_root_path = work_dir / "plan_summary.json"

    counts_by_subgate: dict[str, int] = {}
    counts_by_gate: dict[str, int] = {}
    counts_by_modality: dict[str, int] = {}
    counts_by_branch: dict[str, int] = {}
    for t in tasks:
        sg = str(t["subgate"])
        gt = str(t["gate"])
        md = str(t["modality"])
        br = str(t["branch"])
        counts_by_subgate[sg] = counts_by_subgate.get(sg, 0) + 1
        counts_by_gate[gt] = counts_by_gate.get(gt, 0) + 1
        counts_by_modality[md] = counts_by_modality.get(md, 0) + 1
        counts_by_branch[br] = counts_by_branch.get(br, 0) + 1

    manifest_payload = {
        "schema_version": "phenocel_v2_g2_manifest_v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "serving_engine": SERVING_ENGINE,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_repeats": N_REPEATS,
        "sampling": {
            "temperature": SAMPLING_TEMPERATURE,
            "top_p": SAMPLING_TOP_P,
            "top_k": SAMPLING_TOP_K,
        },
        "n_tasks": len(tasks),
        "counts_by_gate": dict(sorted(counts_by_gate.items())),
        "counts_by_subgate": dict(sorted(counts_by_subgate.items())),
        "counts_by_modality": dict(sorted(counts_by_modality.items())),
        "counts_by_branch": dict(sorted(counts_by_branch.items())),
        "tasks": tasks,
    }

    smoke_payload = {
        "schema_version": "phenocel_v2_g2_smoke_v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_tasks": len(smoke_tasks),
        "tasks": smoke_tasks,
    }

    templates_path.write_text(
        json.dumps(templates_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    smoke_path.write_text(
        json.dumps(smoke_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    plan_summary = sanitize_json_payload(
        {
            "schema_version": "phenocel_v2_g2_plan_summary_v1",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "serving_engine": SERVING_ENGINE,
            "offline": bool(offline),
            "n_tasks_total": len(tasks),
            "n_smoke_tasks": len(smoke_tasks),
            "counts_by_gate": dict(sorted(counts_by_gate.items())),
            "counts_by_subgate": dict(sorted(counts_by_subgate.items())),
            "counts_by_modality": dict(sorted(counts_by_modality.items())),
            "counts_by_branch": dict(sorted(counts_by_branch.items())),
            "sha256_parity_audit": {
                "prompt_builder_verified": int(n_verified_pb),
                "format_control_override_verified": int(n_verified_fmt_override),
                "total_verified": int(n_verified_pb + n_verified_fmt_override),
                "all_passed": bool(n_verified_pb == 669 and n_verified_fmt_override == 30),
                "unique_task_ids": len(set(task_ids)),
                "unique_prompt_sha256": len(set(prompt_hashes)),
            },
            "max_prompt_words_approx": int(max_prompt_words),
            "rpe1_control_audit": rpe1_profiles["audit"],
            "smoke_task_ids": [
                {"smoke_label": lbl, "task_id": tid} for lbl, tid in smoke_task_ids
            ],
            "files": {
                "templates_json": str(templates_path),
                "templates_bytes": int(templates_path.stat().st_size),
                "manifest_json": str(manifest_path),
                "manifest_bytes": int(manifest_path.stat().st_size),
                "smoke_tasks_json": str(smoke_path),
                "smoke_tasks_bytes": int(smoke_path.stat().st_size),
                "rpe1_controls_npz": str(rpe1_profiles["rpe1_controls_npz_path"]),
            },
        }
    )

    plan_text = json.dumps(plan_summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    plan_summary_path.write_text(plan_text, encoding="utf-8", newline="\n")
    plan_summary_root_path.write_text(plan_text, encoding="utf-8", newline="\n")
    return dict(plan_summary)


# ---------------------------------------------------------------------------
# CPU Smoke Audit & Cost Projection Helper
# ---------------------------------------------------------------------------


def evaluate_smoke_outputs(
    *,
    smoke_tasks: Sequence[Mapping[str, Any]],
    smoke_records: Sequence[Mapping[str, Any]],
    templates: Mapping[str, Any],
    worker_metrics: Mapping[str, Any],
    n_run_tasks: int = 699,
    checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
    max_num_seqs: int = 128,
    gpu: str = DEFAULT_GPU,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
) -> dict[str, Any]:
    """Audit all 6 smoke modality outputs on CPU and project total run cost with 1.35x margin."""
    vocabs = get_template_gene_vocabs(templates)
    vocab_by_branch: dict[str, frozenset[str]] = {
        "rpe1_crispr": frozenset(vocabs["rpe1"]),
        "k562_crispr": frozenset(vocabs["k562"]),
        "rpe1_renorm": frozenset(vocabs["tahoe"]),
        "tahoe_native": frozenset(vocabs["tahoe"]),
    }

    rec_by_tid = {str(r["task_id"]): r for r in smoke_records}
    per_task_audit: list[dict[str, Any]] = []
    gate_failures: list[str] = []

    n_errors = 0
    n_empty = 0
    n_leakage = 0
    tot_head_valid = 0
    tot_head_total = 0
    tot_full_valid = 0
    tot_full_total = 0
    tot_vocab_valid = 0
    gen_lengths: list[int] = []
    prompt_lengths: list[int] = []

    for task in smoke_tasks:
        tid = str(task["task_id"])
        smoke_label = str(task.get("smoke_label") or tid)
        rec = rec_by_tid.get(tid)
        if rec is None:
            n_errors += 1
            gate_failures.append(f"Missing smoke output for {smoke_label} ({tid})")
            per_task_audit.append(
                {
                    "smoke_label": smoke_label,
                    "task_id": tid,
                    "passed": False,
                    "error": "missing_record",
                }
            )
            continue

        err = rec.get("error")
        raw_text = str(rec.get("raw_text") or "")
        branch = str(task["branch"])
        vocab = vocab_by_branch[branch]
        up, down, st = parse_and_dedup_stage1(raw_text, vocab)
        fv, ft, hv, ht, late_loop = _count_syntax_tokens(raw_text)
        leaks = detect_leakage_tokens(raw_text)

        p_tok = int(rec.get("prompt_token_count", 0))
        g_tok = int(rec.get("generated_token_count", 0))
        prompt_lengths.append(p_tok)
        gen_lengths.append(g_tok)

        tot_head_valid += hv
        tot_head_total += ht
        tot_full_valid += fv
        tot_full_total += ft
        tot_vocab_valid += int(st["n_vocab_valid"])

        task_failures: list[str] = []
        if err is not None:
            n_errors += 1
            task_failures.append(f"error={err}")
        if st["n_total_tokens"] == 0 or (len(up) + len(down) == 0):
            n_empty += 1
            task_failures.append("empty_output")
        if leaks:
            n_leakage += 1
            task_failures.append(f"leakage={leaks}")
        head_mal_rate = 1.0 - (float(hv) / float(ht)) if ht > 0 else 1.0
        if head_mal_rate > CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE:
            task_failures.append(
                f"head500_malformed_rate={head_mal_rate:.4f} > "
                f"{CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE:.4f}"
            )
        if p_tok + MAX_NEW_TOKENS > MAX_MODEL_LEN:
            task_failures.append(
                f"context_overflow: {p_tok} + {MAX_NEW_TOKENS} > {MAX_MODEL_LEN}"
            )

        if task_failures:
            gate_failures.append(f"{smoke_label}: " + "; ".join(task_failures))

        per_task_audit.append(
            {
                "smoke_label": smoke_label,
                "task_id": tid,
                "modality": str(task["modality"]),
                "branch": branch,
                "prompt_token_count": p_tok,
                "generated_token_count": g_tok,
                "finish_reason": str(rec.get("finish_reason") or ""),
                "n_total_word_tokens": int(st["n_total_tokens"]),
                "n_unique_up": len(up),
                "n_unique_down": len(down),
                "syntax_valid_rate": (float(fv) / float(ft)) if ft > 0 else 0.0,
                "vocab_valid_rate": (
                    float(st["n_vocab_valid"]) / float(ft) if ft > 0 else 0.0
                ),
                "head500_malformed_token_rate": float(head_mal_rate),
                "is_late_tail_loop": bool(late_loop),
                "leakage_hits": leaks,
                "sample_head_tokens": raw_text.split()[:12],
                "error": err,
                "passed": len(task_failures) == 0,
            }
        )

    global_head_malformed = (
        1.0 - (float(tot_head_valid) / float(tot_head_total)) if tot_head_total > 0 else 1.0
    )
    global_full_malformed = (
        1.0 - (float(tot_full_valid) / float(tot_full_total)) if tot_full_total > 0 else 1.0
    )
    global_vocab_valid_rate = (
        float(tot_vocab_valid) / float(tot_full_total) if tot_full_total > 0 else 0.0
    )
    max_prompt_tokens = max(prompt_lengths) if prompt_lengths else int(
        worker_metrics.get("max_prompt_tokens", 0)
    )
    if max_prompt_tokens + MAX_NEW_TOKENS > MAX_MODEL_LEN:
        gate_failures.append(
            f"max_prompt_tokens({max_prompt_tokens}) + {MAX_NEW_TOKENS} > {MAX_MODEL_LEN}"
        )
    if global_head_malformed > CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE:
        gate_failures.append(
            f"global_head500_malformed_token_rate={global_head_malformed:.4f} > "
            f"{CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE:.4f}"
        )

    hourly_usd = float(GPU_HOURLY_USD.get(gpu, L40S_HOURLY_USD))
    model_load_s = float(worker_metrics.get("model_load_time_s", 0.0))
    gen_wall_s = float(worker_metrics.get("generation_wall_time_s", 0.0))
    method_wall_s = float(worker_metrics.get("method_wall_time_s", gen_wall_s))
    smoke_gpu_seconds = model_load_s + method_wall_s
    smoke_gross_usd = (smoke_gpu_seconds / 3600.0) * hourly_usd

    smoke_tok_per_s = float(worker_metrics.get("tokens_per_s", 0.0))
    n_smoke_ok = max(1, len(smoke_tasks) - n_errors)
    smoke_per_seq_tok_s = smoke_tok_per_s / float(n_smoke_ok)
    mean_gen_toks = float(np.mean(gen_lengths)) if gen_lengths else float(MAX_NEW_TOKENS)

    # Conservative batch-100 projection grounded in measured per-sequence speed & S2B L40S ceiling.
    eff_batch = min(int(checkpoint_tasks), int(max_num_seqs))
    projected_batch_tok_s = min(
        S2B_VERIFIED_L40S_TOK_S,
        max(smoke_tok_per_s, smoke_per_seq_tok_s * float(eff_batch) * ROOFLINE_BATCH_EFFICIENCY),
    )
    projected_run_tokens = float(n_run_tasks) * max(mean_gen_toks, 2500.0)
    projected_run_gen_s = (
        projected_run_tokens / projected_batch_tok_s if projected_batch_tok_s > 0.0 else 0.0
    )
    projected_run_gpu_s_raw = model_load_s + projected_run_gen_s
    projected_run_usd_raw = (projected_run_gpu_s_raw / 3600.0) * hourly_usd
    projected_run_usd_with_margin = projected_run_usd_raw * BUDGET_SAFETY_MARGIN
    projected_total_usd_with_margin = smoke_gross_usd + projected_run_usd_with_margin

    unscaled_n6_run_s = (
        model_load_s + (projected_run_tokens / smoke_tok_per_s) if smoke_tok_per_s > 0.0 else 0.0
    )
    unscaled_n6_run_usd = (unscaled_n6_run_s / 3600.0) * hourly_usd

    smoke_passed = len(gate_failures) == 0 and len(per_task_audit) == len(smoke_tasks)
    within_budget = projected_total_usd_with_margin <= float(max_budget_usd)

    return dict(
        sanitize_json_payload(
            {
                "schema_version": "phenocel_v2_g2_smoke_results_v1",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "serving_engine": SERVING_ENGINE,
                "gpu": gpu,
                "gpu_name": str(worker_metrics.get("gpu_name") or gpu),
                "gpu_hourly_usd": hourly_usd,
                "package_versions": worker_metrics.get("package_versions"),
                "vllm_config": worker_metrics.get("vllm_config"),
                "enforce_eager": bool(worker_metrics.get("enforce_eager", False)),
                "smoke_passed": bool(smoke_passed),
                "gate_failures": gate_failures,
                "n_smoke_tasks": len(smoke_tasks),
                "n_errors": int(n_errors),
                "n_empty": int(n_empty),
                "n_leakage": int(n_leakage),
                "max_prompt_tokens": int(max_prompt_tokens),
                "max_prompt_plus_4096": int(max_prompt_tokens + MAX_NEW_TOKENS),
                "max_model_len": int(MAX_MODEL_LEN),
                "mean_generated_tokens": float(mean_gen_toks),
                "global_head500_malformed_token_rate": float(global_head_malformed),
                "global_full_malformed_token_rate": float(global_full_malformed),
                "global_vocab_valid_rate": float(global_vocab_valid_rate),
                "smoke_model_load_time_s": float(model_load_s),
                "smoke_generation_wall_time_s": float(gen_wall_s),
                "smoke_method_wall_time_s": float(method_wall_s),
                "smoke_gpu_seconds": float(smoke_gpu_seconds),
                "smoke_gross_usd": float(smoke_gross_usd),
                "smoke_tokens_per_s": float(smoke_tok_per_s),
                "smoke_per_seq_tokens_per_s": float(smoke_per_seq_tok_s),
                "cost_projection": {
                    "n_run_tasks": int(n_run_tasks),
                    "projected_run_tokens": float(projected_run_tokens),
                    "projected_batch_tokens_per_s": float(projected_batch_tok_s),
                    "roofline_batch_efficiency": float(ROOFLINE_BATCH_EFFICIENCY),
                    "safety_margin_multiplier": float(BUDGET_SAFETY_MARGIN),
                    "projected_run_gpu_seconds_raw": float(projected_run_gpu_s_raw),
                    "projected_run_usd_raw": float(projected_run_usd_raw),
                    "projected_run_usd_with_1_35x_margin": float(projected_run_usd_with_margin),
                    "projected_total_usd_with_margin": float(projected_total_usd_with_margin),
                    "unscaled_batch6_upper_bound_usd": float(unscaled_n6_run_usd),
                    "max_budget_usd": float(max_budget_usd),
                    "within_budget": bool(within_budget),
                },
                "per_task_audit": per_task_audit,
            }
        )
    )


def validate_preflight_smoke_and_budget(
    smoke_data: Mapping[str, Any],
    max_budget_usd: float,
    *,
    gpu: str = DEFAULT_GPU,
) -> dict[str, Any]:
    """Enforce hard pre-flight smoke pass and budget cap before launching full Modal run."""
    if not bool(smoke_data.get("smoke_passed")):
        raise RuntimeError(
            f"Pre-flight abort: smoke_passed is False ({smoke_data.get('gate_failures')})"
        )
    cap_usd = float(max_budget_usd)
    cp = smoke_data.get("cost_projection") or {}
    smoke_usd = float(smoke_data.get("smoke_gross_usd", 0.0))
    proj_run_usd = float(cp.get("projected_run_usd_with_1_35x_margin", 0.0))
    proj_total_usd = smoke_usd + proj_run_usd
    if proj_total_usd > cap_usd:
        raise BudgetLimitAbortError(
            f"Pre-flight budget abort: smoke (${smoke_usd:.4f}) + projected run "
            f"(${proj_run_usd:.4f}) = ${proj_total_usd:.4f} "
            f"> --max-budget-usd ${cap_usd:.2f}"
        )

    hourly_usd = float(GPU_HOURLY_USD.get(gpu, L40S_HOURLY_USD))
    remaining_usd = max(0.0, cap_usd - smoke_usd - 0.05)
    max_run_gpu_sec = int((remaining_usd / hourly_usd) * 3600.0)
    if max_run_gpu_sec < 60:
        raise BudgetLimitAbortError(
            f"Pre-flight budget abort: remaining budget ${remaining_usd:.3f} insufficient"
        )
    return {
        "smoke_usd": smoke_usd,
        "proj_run_usd": proj_run_usd,
        "proj_total_usd": proj_total_usd,
        "hourly_usd": hourly_usd,
        "remaining_usd": remaining_usd,
        "max_run_gpu_sec": max_run_gpu_sec,
    }


# ---------------------------------------------------------------------------
# Phase 2 Pure-NumPy Statistical & Hygiene Helpers (Zero Heavy Top-Level Deps)
# ---------------------------------------------------------------------------


def _portable_path_str(path: Path | str | None) -> str | None:
    """Serialize filesystem paths without leaking local usernames or OS backslashes."""
    if path is None:
        return None
    p = Path(path) if not isinstance(path, Path) else path
    try:
        resolved = p.resolve()
    except OSError:
        return p.as_posix().replace("\\", "/")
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
    return p.as_posix().replace("\\", "/")


def _sanitize_portable_paths_recursive(obj: Any, *, key_name: str = "") -> Any:
    """Normalize any embedded filesystem path strings to POSIX relative form."""
    if isinstance(obj, Path):
        return _portable_path_str(obj)
    if isinstance(obj, Mapping):
        return {
            str(k): _sanitize_portable_paths_recursive(v, key_name=str(k))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_portable_paths_recursive(v, key_name=key_name) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_portable_paths_recursive(v, key_name=key_name) for v in obj]
    if isinstance(obj, str):
        kl = key_name.lower()
        looks_like_path = (
            kl.endswith(("_path", "_json", "_npz", "_root", "_dir"))
            or "\\" in obj
            or (len(obj) >= 3 and obj[1] == ":" and obj[2] in ("/", "\\"))
        )
        if looks_like_path:
            return _portable_path_str(Path(obj))
    return obj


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
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _safe_float(val: float | np.floating[Any]) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Expected finite float, got {val!r}")
    return fval


def parse_and_dedup_stage1_ordered(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> list[str]:
    """Return deduplicated signed tokens ``["+G1", "-G2", ...]`` in left-to-right emission order."""
    vocab_upper = (
        valid_genes
        if isinstance(valid_genes, frozenset)
        else {str(g).upper() for g in valid_genes}
    )
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in str(raw_text or "").split():
        if not _SIGNED_GENE_TOKEN_RE.match(tok):
            continue
        gene = tok[1:].upper()
        if gene not in vocab_upper or gene in seen:
            continue
        seen.add(gene)
        ordered.append(f"{tok[0]}{gene}")
    return ordered


def compute_stage1_reciprocal_weights(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
) -> dict[str, float]:
    """Compute signed reciprocal-rank weights ``w_r = ±1 / log2(r + 1)`` for deduplicated lists."""
    weights: dict[str, float] = {}
    for rank, gene in enumerate(up_genes, start=1):
        weights[str(gene).upper()] = 1.0 / math.log2(rank + 1)
    for rank, gene in enumerate(down_genes, start=1):
        weights[str(gene).upper()] = -1.0 / math.log2(rank + 1)
    return weights


def aggregate_stage1_consensus(
    replicate_lists: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Aggregate deduplicated Stage 1 replicates into consensus ``(w_bar, pi)``."""
    n_reps = len(replicate_lists)
    if n_reps == 0:
        return {}, {}
    w_sum: dict[str, float] = {}
    sign_sum: dict[str, float] = {}
    for up_genes, down_genes in replicate_lists:
        rep_w = compute_stage1_reciprocal_weights(up_genes, down_genes)
        for gene, val in rep_w.items():
            w_sum[gene] = w_sum.get(gene, 0.0) + val
            sign_sum[gene] = sign_sum.get(gene, 0.0) + (1.0 if val > 0.0 else -1.0)
    w_bar = {g: v / float(n_reps) for g, v in w_sum.items() if v != 0.0}
    pi = {g: abs(sign_sum[g]) / float(n_reps) for g in w_sum}
    return w_bar, pi


def consensus_to_ranked_signed_tokens(
    w_bar: Mapping[str, float],
    top_k: int | None = None,
) -> list[str]:
    """Emit ranked ``+GENE`` / ``-GENE`` tokens ordered by descending ``|w_bar[g]|``."""
    items = [
        (str(gene).upper(), float(weight))
        for gene, weight in w_bar.items()
        if weight != 0.0 and math.isfinite(weight)
    ]
    items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    if top_k is not None:
        items = items[: max(0, int(top_k))]
    return [f"+{gene}" if weight > 0.0 else f"-{gene}" for gene, weight in items]


def w_bar_l2_norm(w_bar: Mapping[str, float]) -> float:
    """Return exact Euclidean norm ``||w_bar||_2`` of a sparse Stage 1 weight mapping."""
    if not w_bar:
        return 0.0
    total = sum(float(v) * float(v) for v in w_bar.values() if math.isfinite(v))
    return float(math.sqrt(max(0.0, total)))


def w_bar_cosine(w_a: Mapping[str, float], w_b: Mapping[str, float]) -> float:
    """Return cosine similarity between two sparse Stage 1 weight mappings (never NaN)."""
    if not w_a or not w_b:
        return 0.0
    norm_a = w_bar_l2_norm(w_a)
    norm_b = w_bar_l2_norm(w_b)
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    small, large = (w_a, w_b) if len(w_a) <= len(w_b) else (w_b, w_a)
    dot = sum(float(v) * float(large[g]) for g, v in small.items() if g in large)
    return float(max(-1.0, min(1.0, dot / (norm_a * norm_b))))


def signed_jaccard(
    list_a: Sequence[str],
    list_b: Sequence[str],
    top_k: int,
) -> float:
    """Compute signed Top-k Jaccard similarity ``|A_k ∩ B_k| / |A_k U B_k|``."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k})")
    set_a = set(list_a[:top_k])
    set_b = set(list_b[:top_k])
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def rank_biased_overlap_both(
    list_a: Sequence[str],
    list_b: Sequence[str],
    *,
    p: float = 0.9,
    depth: int = 50,
) -> tuple[float, float]:
    """Return ``(rbo_normalized, rbo_raw)`` (Webber et al., 2010) up to ``depth``."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1) (got {p!r})")
    if depth < 1:
        raise ValueError(f"depth must be >= 1 (got {depth})")

    a = list(list_a[:depth])
    b = list(list_b[:depth])
    eff_depth = min(depth, max(len(a), len(b)))
    if eff_depth == 0:
        return 0.0, 0.0

    seen_a: set[str] = set()
    seen_b: set[str] = set()
    overlap = 0
    weighted_sum = 0.0
    weight = 1.0 - p
    weight_total = 0.0

    for d in range(1, eff_depth + 1):
        if d <= len(a):
            item_a = a[d - 1]
            if item_a not in seen_a:
                seen_a.add(item_a)
                if item_a in seen_b:
                    overlap += 1
        if d <= len(b):
            item_b = b[d - 1]
            if item_b not in seen_b:
                seen_b.add(item_b)
                if item_b in seen_a:
                    overlap += 1
        weighted_sum += weight * (overlap / d)
        weight_total += weight
        weight *= p

    rbo_raw = float(max(0.0, min(1.0, weighted_sum)))
    rbo_norm = float(max(0.0, min(1.0, weighted_sum / weight_total))) if weight_total > 0.0 else 0.0
    return rbo_norm, rbo_raw


def rank_biased_overlap(
    list_a: Sequence[str],
    list_b: Sequence[str],
    *,
    p: float = 0.9,
    depth: int = 50,
) -> float:
    """Return finite-depth normalized ``RBO_p`` at ``depth``."""
    rbo_norm, _ = rank_biased_overlap_both(list_a, list_b, p=p, depth=depth)
    return rbo_norm


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    """Compute 1-indexed tie-aware average ranks in pure NumPy."""
    n = int(arr.size)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Pearson correlation on delta vectors returning ``0.0`` on zero variance."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    dx = x64 - float(np.mean(x64))
    dy = y64 - float(np.mean(y64))
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    val = float(np.dot(dx, dy) / denom)
    return float(max(-1.0, min(1.0, val)))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman correlation on delta vectors returning ``0.0`` on zero variance."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    return _safe_pearson(
        _average_ranks(np.asarray(x, dtype=np.float64)),
        _average_ranks(np.asarray(y, dtype=np.float64)),
    )


def _safe_cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy cosine similarity returning ``0.0`` on zero norm."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    nx = float(np.linalg.norm(x64))
    ny = float(np.linalg.norm(y64))
    denom = nx * ny
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(x64, y64)) / denom)))


def _safe_cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Return ``1 - cos(x, y)`` (with ``0.0`` if both vectors are zero)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    nx = float(np.linalg.norm(x64))
    ny = float(np.linalg.norm(y64))
    if nx == 0.0 and ny == 0.0:
        return 0.0
    if nx == 0.0 or ny == 0.0:
        return 1.0
    return float(max(0.0, min(2.0, 1.0 - float(np.dot(x64, y64)) / (nx * ny))))


def _safe_pearson_with_pvalue(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, float | int]:
    """Return delta Pearson ``r`` and two-sided p-value (zero-variance safe, never NaN)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n = int(x64.size)
    r = _safe_pearson(x64, y64)
    if n < 3 or float(np.std(x64)) <= 0.0 or float(np.std(y64)) <= 0.0:
        return {"n": n, "r": float(r), "pvalue": 1.0}
    from scipy import stats

    res = stats.pearsonr(x64, y64)
    p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    return {"n": n, "r": float(r), "pvalue": float(max(0.0, min(1.0, p)))}


def _safe_spearman_with_pvalue(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> dict[str, float | int]:
    """Return delta Spearman ``rho`` and two-sided p-value (zero-variance safe, never NaN)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    n = int(x64.size)
    rho = _safe_spearman(x64, y64)
    if n < 3 or float(np.std(x64)) <= 0.0 or float(np.std(y64)) <= 0.0:
        return {"n": n, "rho": float(rho), "pvalue": 1.0}
    from scipy import stats

    res = stats.spearmanr(x64, y64)
    p = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    return {"n": n, "rho": float(rho), "pvalue": float(max(0.0, min(1.0, p)))}


def _safe_wilcoxon(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray | None = None,
    *,
    alternative: str = "two-sided",
) -> dict[str, float | int | str]:
    """Paired (or 1-sample vs 0) Wilcoxon signed-rank test, zero-diff safe (never NaN)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.zeros_like(a) if y is None else np.asarray(y, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(f"Invalid arrays for Wilcoxon test: {a.shape} vs {b.shape}")
    diffs = a - b
    n_gt = int(np.sum(diffs > 0.0))
    n_lt = int(np.sum(diffs < 0.0))
    n_tied = int(np.sum(diffs == 0.0))
    n_nonzero = n_gt + n_lt
    if n_nonzero == 0:
        stat_val, p_val = 0.0, 1.0
    else:
        from scipy import stats

        res = stats.wilcoxon(a, b, alternative=alternative, zero_method="wilcox")
        stat_val = _safe_float(res.statistic)
        p_val = _safe_float(res.pvalue)
    return {
        "alternative": str(alternative),
        "n_pairs": int(a.size),
        "n_nonzero": n_nonzero,
        "n_gt": n_gt,
        "n_lt": n_lt,
        "n_tied": n_tied,
        "median_diff_x_minus_y": _safe_float(np.median(diffs)),
        "mean_diff_x_minus_y": _safe_float(np.mean(diffs)),
        "statistic": stat_val,
        "pvalue": p_val,
    }


def _summarize_scalar_stats(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Compact deterministic summary statistics for a 1D finite numeric sequence."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "max": 0.0,
        }
    return {
        "n": int(arr.size),
        "mean": _safe_float(np.mean(arr)),
        "median": _safe_float(np.median(arr)),
        "std": _safe_float(np.std(arr)),
        "min": _safe_float(np.min(arr)),
        "p25": _safe_float(np.percentile(arr, 25)),
        "p75": _safe_float(np.percentile(arr, 75)),
        "max": _safe_float(np.max(arr)),
    }


def compute_robust_location_scale_pure(
    vec: Sequence[float] | np.ndarray,
    eps: float = STAGE2_ZSCORE_EPS,
) -> tuple[float, float, float, bool]:
    """Bit-exact pure-NumPy port of ``phenocel.scoring.compute_robust_location_scale``."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"vec must be non-empty 1D (got shape {arr.shape})")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("vec must contain only finite values")

    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0.0:
        return med, mad, 1.4826 * mad + eps, False

    non_med = arr[arr != med]
    if non_med.size == 0:
        return med, 0.0, float(eps), True

    nz_mad = float(np.median(np.abs(non_med - med)))
    nz_iqr = float(np.percentile(non_med, 75) - np.percentile(non_med, 25))
    nz_std = float(np.std(non_med))
    if nz_mad > 0.0:
        fallback = 1.4826 * nz_mad
    elif nz_iqr > 0.0:
        fallback = nz_iqr / 1.349
    elif nz_std > 0.0:
        fallback = nz_std
    else:
        fallback = float(np.mean(np.abs(non_med - med)))
    return med, mad, fallback + eps, False


def robust_zscore_pure(
    vec: Sequence[float] | np.ndarray,
    eps: float = STAGE2_ZSCORE_EPS,
) -> np.ndarray:
    """Standardize a 1D vector via median / ``1.4826 * MAD`` with exact zero-MAD fallback."""
    arr = np.asarray(vec, dtype=np.float64)
    med, _mad, scale, is_const = compute_robust_location_scale_pure(arr, eps=eps)
    if is_const:
        return np.zeros(arr.shape, dtype=np.float64)
    return ((arr - med) / scale).astype(np.float64, copy=False)


def row_robust_zscore_matrix(mat: np.ndarray, eps: float = STAGE2_ZSCORE_EPS) -> np.ndarray:
    """Apply ``robust_zscore_pure`` independently to each row of a 2D matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"mat must be 2D (got shape {arr.shape})")
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(arr.shape[0]):
        out[i] = robust_zscore_pure(arr[i], eps=eps)
    return out


def compute_exact_binary_auroc_pure(
    scores: np.ndarray,
    pos_indices: np.ndarray,
) -> float:
    """Exact tie-safe Mann-Whitney U AUROC using pure-NumPy average ranks."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = np.asarray(pos_indices, dtype=np.int64).ravel()
    n_total = int(s.size)
    n_pos = int(pos.size)
    n_neg = n_total - n_pos
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError(f"AUROC requires >=1 positive and >=1 negative (got {n_pos}, {n_neg})")
    ranks = _average_ranks(s)
    rank_sum_pos = float(np.sum(ranks[pos]))
    u_stat = rank_sum_pos - (float(n_pos) * float(n_pos + 1)) / 2.0
    return float(max(0.0, min(1.0, u_stat / (float(n_pos) * float(n_neg)))))


def compute_pds_matrix(
    q_matrix: np.ndarray,
    ref_matrix: np.ndarray,
    *,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Compute Perturbation Discrimination Score (PDS) with 1-indexed tie-aware midranks.

    Also returns ``top1_accuracy``, ``top5_accuracy``, ``mean_rank``, ``median_rank``, and
    ``pairwise_auroc`` (diagonal vs off-diagonal over the ``K x K`` matrix).
    Guaranteed invariants:
    - Exact match (``Q == R`` with distinct rows): ``mean_pds = 1.0``, ``pairwise_auroc = 1.0``.
    - Collapsed zero-residual model (``Q == 0``): ``mean_pds = 0.500``, ``pairwise_auroc = 0.500``.
    """
    q = np.asarray(q_matrix, dtype=np.float64)
    r = np.asarray(ref_matrix, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape != r.shape:
        raise ValueError(f"q_matrix and ref_matrix must share 2D shape (got {q.shape}, {r.shape})")
    k = int(q.shape[0])
    if k < 2:
        raise ValueError(f"PDS requires at least 2 perturbations (got {k})")

    if metric == "l1":
        dists = np.empty((k, k), dtype=np.float64)
        for i in range(k):
            dists[i] = np.sum(np.abs(r - q[i]), axis=1)
    elif metric == "cosine":
        q_norms = np.linalg.norm(q, axis=1)
        r_norms = np.linalg.norm(r, axis=1)
        dots = q @ r.T
        denom = np.outer(q_norms, r_norms)
        dists = np.ones((k, k), dtype=np.float64)
        valid = denom > 0.0
        dists[valid] = 1.0 - np.clip(dots[valid] / denom[valid], -1.0, 1.0)
        both_zero = np.outer(q_norms == 0.0, r_norms == 0.0)
        dists[both_zero] = 0.0
    else:
        raise ValueError(f"Unsupported PDS distance metric {metric!r}; expected 'l1' or 'cosine'")

    pds_vals = np.empty(k, dtype=np.float64)
    ranks = np.empty(k, dtype=np.float64)
    top1_hits = 0
    top5_hits = 0
    for i in range(k):
        row_d = dists[i]
        d_self = float(row_d[i])
        n_lt = int(np.sum(row_d < d_self))
        n_eq = int(np.sum(row_d == d_self))
        rank_1idx = 1.0 + float(n_lt) + 0.5 * float(n_eq - 1)
        ranks[i] = rank_1idx
        pds_vals[i] = 1.0 - (rank_1idx - 1.0) / float(k - 1)
        if rank_1idx == 1.0:
            top1_hits += 1
        if rank_1idx <= 5.0:
            top5_hits += 1

    # Exact diagonal vs off-diagonal pairwise AUROC on -dists (higher = closer / higher cosine).
    flat_scores = (-dists).ravel()
    diag_flat_idx = np.arange(k, dtype=np.int64) * (k + 1)
    pairwise_auroc = compute_exact_binary_auroc_pure(flat_scores, diag_flat_idx)

    return {
        "n_perturbations": k,
        "metric": metric,
        "mean_pds": float(np.mean(pds_vals)),
        "median_pds": float(np.median(pds_vals)),
        "std_pds": float(np.std(pds_vals)),
        "top1_accuracy": float(top1_hits / k),
        "top5_accuracy": float(top5_hits / k),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "pairwise_auroc": float(pairwise_auroc),
        "per_perturbation_pds": [float(v) for v in pds_vals],
    }


def compute_des_vs_reference(
    pred_vec: np.ndarray,
    ref_vec: np.ndarray,
    *,
    top_k_list: Sequence[int] = (100, 150),
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute DES sign concordance and signed DEG Jaccard vs experimental reference deltas."""
    p = np.asarray(pred_vec, dtype=np.float64).ravel()
    r = np.asarray(ref_vec, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValueError(f"pred_vec shape {p.shape} != ref_vec shape {r.shape}")
    g = int(r.size)
    idx_all = np.arange(g, dtype=np.int64)
    abs_r = np.abs(r)
    abs_p = np.abs(p)

    # Deterministic tie-breaking by ascending gene index.
    ref_order = np.lexsort((idx_all, -abs_r))
    ref_nz_order = ref_order[abs_r[ref_order] > eps]
    pred_order = np.lexsort((idx_all, -abs_p))
    pred_nz_order = pred_order[abs_p[pred_order] > eps]

    out: dict[str, float] = {}
    for k in top_k_list:
        k_int = int(k)
        r_top = ref_nz_order[:k_int]
        p_top = pred_nz_order[:k_int]
        if r_top.size == 0:
            out[f"sign_concordance_top{k_int}"] = 0.0
            out[f"nonzero_pred_sign_concordance_top{k_int}"] = 0.0
            out[f"pred_nonzero_coverage_top{k_int}"] = 0.0
        else:
            p_sub = p[r_top]
            r_sub = r[r_top]
            nz_mask = np.abs(p_sub) > eps
            out[f"sign_concordance_top{k_int}"] = float(
                np.mean(np.sign(p_sub) == np.sign(r_sub))
            )
            out[f"pred_nonzero_coverage_top{k_int}"] = float(np.mean(nz_mask))
            out[f"nonzero_pred_sign_concordance_top{k_int}"] = (
                float(np.mean(np.sign(p_sub[nz_mask]) == np.sign(r_sub[nz_mask])))
                if bool(np.any(nz_mask))
                else 0.0
            )
        r_set = {f"+{int(j)}" if r[j] > 0.0 else f"-{int(j)}" for j in r_top.tolist()}
        p_set = {f"+{int(j)}" if p[j] > 0.0 else f"-{int(j)}" for j in p_top.tolist()}
        union = r_set | p_set
        out[f"signed_top{k_int}_deg_jaccard"] = (
            float(len(r_set & p_set) / len(union)) if union else 0.0
        )
    return out


def compute_symmetric_cross_cell_comparison(
    items_a: Sequence[Any],
    items_b: Sequence[Any],
    metric_fn: Callable[[Any, Any], float],
) -> dict[str, float | int]:
    """Adjustment #1: Symmetric ``i != j`` cross-condition pairing vs ``i < j`` intra-noise floor.

    Strictly excludes ``i == j`` from primary cross-condition comparison so shared control-cell
    identity cannot inflate similarity or deflate distance; reports ``same_cell_i_eq_j_diagnostic``
    separately as a clearly labeled secondary diagnostic.
    """
    n = len(items_a)
    if n != len(items_b) or n < 2:
        raise ValueError(
            f"Symmetric cross-cell comparison requires equal lengths >= 2 "
            f"(got {len(items_a)}, {len(items_b)})"
        )
    cross_vals = [
        float(metric_fn(items_a[i], items_b[j]))
        for i in range(n)
        for j in range(n)
        if i != j
    ]
    intra_a_vals = [
        float(metric_fn(items_a[i], items_a[j]))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    intra_b_vals = [
        float(metric_fn(items_b[i], items_b[j]))
        for i in range(n)
        for j in range(i + 1, n)
    ]
    same_cell_vals = [float(metric_fn(items_a[i], items_b[i])) for i in range(n)]

    intra_a_mean = float(np.mean(intra_a_vals))
    intra_b_mean = float(np.mean(intra_b_vals))
    return {
        "cross_i_neq_j_mean": float(np.mean(cross_vals)),
        "cross_i_neq_j_median": float(np.median(cross_vals)),
        "intra_a_i_lt_j_mean": intra_a_mean,
        "intra_b_i_lt_j_mean": intra_b_mean,
        "intra_pooled_i_lt_j_mean": float(0.5 * (intra_a_mean + intra_b_mean)),
        "same_cell_i_eq_j_diagnostic": float(np.mean(same_cell_vals)),
        "n_cross_pairs": len(cross_vals),
        "n_intra_pairs": len(intra_a_vals),
        "n_same_cell_pairs": len(same_cell_vals),
    }


def compute_linear_and_ols_residuals(
    v_a: np.ndarray,
    v_b: np.ndarray,
    v_ab: np.ndarray,
) -> dict[str, Any]:
    """Compute additive, average, and orthogonal no-intercept 2-var OLS residuals.

    Anti-subadditivity control: if ``v_ab = alpha * v_a + beta * v_b`` (for ANY linear mixture,
    such as ``0.5 * (v_a + v_b)``), then ``res_ols == 0`` identically whereas ``res_add != 0``.
    """
    a = np.asarray(v_a, dtype=np.float64).ravel()
    b = np.asarray(v_b, dtype=np.float64).ravel()
    ab = np.asarray(v_ab, dtype=np.float64).ravel()
    if a.shape != b.shape or a.shape != ab.shape or a.size == 0:
        raise ValueError(f"Mismatched vector shapes: {a.shape}, {b.shape}, {ab.shape}")

    res_add = ab - (a + b)
    res_avg = ab - 0.5 * (a + b)

    x_mat = np.column_stack([a, b])
    coeffs, _, _, _ = np.linalg.lstsq(x_mat, ab, rcond=None)
    alpha = float(coeffs[0]) if math.isfinite(float(coeffs[0])) else 0.0
    beta = float(coeffs[1]) if math.isfinite(float(coeffs[1])) else 0.0
    v_hat = alpha * a + beta * b
    res_ols = ab - v_hat

    ss_res = float(np.dot(res_ols, res_ols))
    ss_tot_unc = float(np.dot(ab, ab))
    ab_c = ab - float(np.mean(ab))
    ss_tot_c = float(np.dot(ab_c, ab_c))
    r2_unc = float(max(0.0, min(1.0, 1.0 - ss_res / ss_tot_unc))) if ss_tot_unc > 0.0 else 0.0
    r2_c = float(1.0 - ss_res / ss_tot_c) if ss_tot_c > 0.0 else 0.0

    return {
        "res_add": res_add,
        "res_avg": res_avg,
        "res_ols": res_ols,
        "alpha": alpha,
        "beta": beta,
        "alpha_plus_beta": float(alpha + beta),
        "r2_ols_uncentered": r2_unc,
        "r2_ols_centered": r2_c,
        "ols_residual_norm_ratio": (
            float(math.sqrt(ss_res) / math.sqrt(ss_tot_unc)) if ss_tot_unc > 0.0 else 0.0
        ),
    }


def compute_dual_component_retention(
    res_a: np.ndarray,
    res_b: np.ndarray,
    res_ab: np.ndarray,
    w_bar_ab: Mapping[str, float],
    gene_vocab: Sequence[str],
    *,
    top_k: int = 50,
    eps: float = 1e-6,
) -> dict[str, float | int]:
    """Measure retention of A-specific and B-specific DEGs in combinatorial ``AB``."""
    a = np.asarray(res_a, dtype=np.float64).ravel()
    b = np.asarray(res_b, dtype=np.float64).ravel()
    ab = np.asarray(res_ab, dtype=np.float64).ravel()
    g = len(gene_vocab)
    if a.size != g or b.size != g or ab.size != g:
        raise ValueError(f"Expected vectors of length {g}, got {a.size}, {b.size}, {ab.size}")

    def _select_specific(primary: np.ndarray, other: np.ndarray) -> np.ndarray:
        abs_p = np.abs(primary)
        abs_o = np.abs(other)
        active = abs_p > eps
        strict_mask = active & ((abs_p > 2.0 * abs_o) | (np.sign(primary) != np.sign(other)))
        strict_idx = np.flatnonzero(strict_mask)
        if strict_idx.size > 0:
            order_s = np.lexsort((strict_idx, -abs_p[strict_idx]))
            selected = strict_idx[order_s][:top_k]
        else:
            selected = np.empty(0, dtype=np.int64)
        if selected.size < top_k:
            chosen = set(selected.tolist())
            rem = np.asarray(
                [i for i in np.flatnonzero(active).tolist() if i not in chosen], dtype=np.int64
            )
            if rem.size > 0:
                margin = abs_p[rem] - abs_o[rem]
                order_r = np.lexsort((rem, -margin))
                fill = rem[order_r][: (top_k - selected.size)]
                selected = np.concatenate([selected, fill])
        return selected

    def _score_subset(sel_idx: np.ndarray, comp_vec: np.ndarray) -> dict[str, float | int]:
        if sel_idx.size == 0:
            return {
                "n_selected": 0,
                "sign_match_rate": 0.0,
                "sign_only_rate": 0.0,
                "stage1_support_rate": 0.0,
            }
        comp_sub = comp_vec[sel_idx]
        ab_sub = ab[sel_idx]
        same_sign = np.sign(ab_sub) == np.sign(comp_sub)
        nontrivial = same_sign & (np.abs(ab_sub) >= 0.1 * np.abs(comp_sub))
        sign_only = same_sign & (np.abs(ab_sub) > eps)
        s1_hits = 0
        for idx_i, c_val in zip(sel_idx.tolist(), comp_sub.tolist(), strict=True):
            w_val = float(w_bar_ab.get(str(gene_vocab[idx_i]).upper(), 0.0))
            if w_val * c_val > 0.0:
                s1_hits += 1
        return {
            "n_selected": int(sel_idx.size),
            "sign_match_rate": float(np.mean(nontrivial)),
            "sign_only_rate": float(np.mean(sign_only)),
            "stage1_support_rate": float(s1_hits / sel_idx.size),
        }

    sel_a = _select_specific(a, b)
    sel_b = _select_specific(b, a)
    st_a = _score_subset(sel_a, a)
    st_b = _score_subset(sel_b, b)

    ret_a = float(st_a["sign_match_rate"])
    ret_b = float(st_b["sign_match_rate"])
    s1_a = float(st_a["stage1_support_rate"])
    s1_b = float(st_b["stage1_support_rate"])
    return {
        "n_a_specific": int(st_a["n_selected"]),
        "n_b_specific": int(st_b["n_selected"]),
        "retention_a_sign_match": ret_a,
        "retention_b_sign_match": ret_b,
        "min_retention_sign_match": float(min(ret_a, ret_b)),
        "dominance_ratio_sign_match": float(abs(ret_a - ret_b) / (ret_a + ret_b + 1e-12)),
        "retention_a_sign_only": float(st_a["sign_only_rate"]),
        "retention_b_sign_only": float(st_b["sign_only_rate"]),
        "min_retention_sign_only": float(
            min(float(st_a["sign_only_rate"]), float(st_b["sign_only_rate"]))
        ),
        "retention_a_stage1_support": s1_a,
        "retention_b_stage1_support": s1_b,
        "min_retention_stage1_support": float(min(s1_a, s1_b)),
        "dominance_ratio_stage1_support": float(abs(s1_a - s1_b) / (s1_a + s1_b + 1e-12)),
    }


def compute_dose_monotonicity_summary(
    vals_005: Sequence[float] | np.ndarray,
    vals_05: Sequence[float] | np.ndarray,
    vals_5: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute amplitude monotonicity rates, median fold-changes, and paired Wilcoxon tests."""
    v005 = np.asarray(vals_005, dtype=np.float64).ravel()
    v05 = np.asarray(vals_05, dtype=np.float64).ravel()
    v5 = np.asarray(vals_5, dtype=np.float64).ravel()
    if not (v005.shape == v05.shape == v5.shape) or v005.size == 0:
        raise ValueError(f"Invalid dose arrays: {v005.shape}, {v05.shape}, {v5.shape}")
    eps_r = 1e-12
    return {
        "n_drugs": int(v005.size),
        "summary_by_dose": {
            "0.05_uM": _summarize_scalar_stats(v005),
            "0.5_uM": _summarize_scalar_stats(v05),
            "5.0_uM": _summarize_scalar_stats(v5),
        },
        "gt_5_over_005_rate": _safe_float(np.mean(v5 > v005)),
        "strict_005_lt_05_lt_5_rate": _safe_float(np.mean((v005 < v05) & (v05 < v5))),
        "gt_05_over_005_rate": _safe_float(np.mean(v05 > v005)),
        "gt_5_over_05_rate": _safe_float(np.mean(v5 > v05)),
        "median_fold_5_over_005": _safe_float(np.median(v5 / (v005 + eps_r))),
        "median_fold_05_over_005": _safe_float(np.median(v05 / (v005 + eps_r))),
        "median_fold_5_over_05": _safe_float(np.median(v5 / (v05 + eps_r))),
        "wilcoxon_005_less_5": _safe_wilcoxon(v005, v5, alternative="less"),
        "wilcoxon_005_less_05": _safe_wilcoxon(v005, v05, alternative="less"),
        "wilcoxon_05_less_5": _safe_wilcoxon(v05, v5, alternative="less"),
    }


def _standardize_columns_with_params(
    mat: np.ndarray,
    col_medians: np.ndarray,
    col_scales: np.ndarray,
    col_is_const: np.ndarray,
) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    out = (arr - col_medians[None, :]) / col_scales[None, :]
    if bool(np.any(col_is_const)):
        out[:, col_is_const] = 0.0
    return out


def _fit_column_robust_params(
    mat: np.ndarray,
    *,
    eps: float = STAGE2_ZSCORE_EPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(mat, dtype=np.float64)
    g = int(arr.shape[1])
    meds = np.empty(g, dtype=np.float64)
    scales = np.empty(g, dtype=np.float64)
    is_c = np.zeros(g, dtype=np.bool_)
    for j in range(g):
        med, _mad, sc, cst = compute_robust_location_scale_pure(arr[:, j], eps=eps)
        meds[j] = med
        scales[j] = sc
        is_c[j] = cst
    return meds, scales, is_c


def compute_dual_scale_dose_matrix(
    pred_by_dose: Mapping[float, np.ndarray],
    real_all_by_dose: Mapping[float, np.ndarray],
    real_panel_row_indices: Mapping[float, Sequence[int]],
    *,
    doses: Sequence[float] = GATE_C_DOSES_UM,
    eps: float = STAGE2_ZSCORE_EPS,
) -> dict[str, Any]:
    """Adjustment #3: Dual-scale 3x3 dose-vs-dose matrix (per-dose vs pooled across doses).

    Evaluates three complementary standardization modes:
    1. ``per_dose_col_then_row_zscore``: column-standardize Tahoe ``cell_eval`` independently
       within each dose across all Tahoe drugs, then row-robust-Z; pred uses row-robust-Z.
    2. ``pooled_across_doses_col_then_row_zscore``: ONE single per-gene median/MAD pooled
       across all Tahoe drug-dose rows, applied uniformly to all 3 doses, then row-robust-Z.
    3. ``pooled_across_doses_col_zscore_unscaled_rows``: ONE single pooled per-gene column
       transform on Tahoe AND one single pooled per-gene column transform on CellGemma,
       preserving raw row amplitude scaling across ``0.05 -> 0.5 -> 5.0 uM``.
    """
    dose_list = [float(d) for d in doses]
    dose_labels = {d: f"{d}_uM" for d in dose_list}

    def _eval_3x3(
        p_mats: Mapping[float, np.ndarray],
        r_mats: Mapping[float, np.ndarray],
        *,
        include_l2_wilcoxon: bool = False,
    ) -> dict[str, Any]:
        matrix: dict[str, dict[str, Any]] = {}
        per_drug_cos_map: dict[tuple[float, float], np.ndarray] = {}
        per_drug_sp_map: dict[tuple[float, float], np.ndarray] = {}
        per_drug_l2_map: dict[tuple[float, float], np.ndarray] = {}

        for dp in dose_list:
            dp_lbl = dose_labels[dp]
            matrix[dp_lbl] = {}
            pm = np.asarray(p_mats[dp], dtype=np.float64)
            k = int(pm.shape[0])
            for dr in dose_list:
                dr_lbl = dose_labels[dr]
                rm = np.asarray(r_mats[dr], dtype=np.float64)
                if pm.shape != rm.shape:
                    raise ValueError(f"Shape mismatch ({dp}, {dr}): {pm.shape} vs {rm.shape}")

                p_norms = np.linalg.norm(pm, axis=1)
                r_norms = np.linalg.norm(rm, axis=1)
                denom = np.outer(p_norms, r_norms)
                cos_mat = np.zeros((k, k), dtype=np.float64)
                valid = denom > 0.0
                cos_mat[valid] = np.clip((pm @ rm.T)[valid] / denom[valid], -1.0, 1.0)
                diag_cos = np.diag(cos_mat)
                off_mask = ~np.eye(k, dtype=np.bool_)
                off_mean = float(np.mean(cos_mat[off_mask]))
                diag_mean = float(np.mean(diag_cos))

                sp_vals = np.asarray(
                    [_safe_spearman(pm[i], rm[i]) for i in range(k)], dtype=np.float64
                )
                l2_vals = np.linalg.norm(pm - rm, axis=1)

                per_drug_cos_map[(dp, dr)] = diag_cos
                per_drug_sp_map[(dp, dr)] = sp_vals
                per_drug_l2_map[(dp, dr)] = l2_vals

                pds_cos = compute_pds_matrix(pm, rm, metric="cosine")
                pds_l1 = compute_pds_matrix(pm, rm, metric="l1")
                matrix[dp_lbl][dr_lbl] = {
                    "mean_per_drug_cosine": _safe_float(diag_mean),
                    "median_per_drug_cosine": _safe_float(np.median(diag_cos)),
                    "mean_per_drug_spearman": _safe_float(np.mean(sp_vals)),
                    "median_per_drug_spearman": _safe_float(np.median(sp_vals)),
                    "mean_per_drug_l2_distance": _safe_float(np.mean(l2_vals)),
                    "median_per_drug_l2_distance": _safe_float(np.median(l2_vals)),
                    "pds_cosine": _safe_float(pds_cos["mean_pds"]),
                    "pds_l1": _safe_float(pds_l1["mean_pds"]),
                    "pairwise_auroc_cosine": _safe_float(pds_cos["pairwise_auroc"]),
                    "diagonal_mean_cosine": _safe_float(diag_mean),
                    "off_diagonal_mean_cosine": _safe_float(off_mean),
                    "diagonal_minus_off_diagonal_cosine": _safe_float(diag_mean - off_mean),
                }

        d_low, d_high = dose_list[0], dose_list[-1]
        tests: dict[str, Any] = {
            "pred_high_gt_pred_low_on_real_high_cosine": _safe_wilcoxon(
                per_drug_cos_map[(d_high, d_high)],
                per_drug_cos_map[(d_low, d_high)],
                alternative="greater",
            ),
            "pred_high_gt_pred_low_on_real_high_spearman": _safe_wilcoxon(
                per_drug_sp_map[(d_high, d_high)],
                per_drug_sp_map[(d_low, d_high)],
                alternative="greater",
            ),
            "pred_low_gt_pred_high_on_real_low_cosine": _safe_wilcoxon(
                per_drug_cos_map[(d_low, d_low)],
                per_drug_cos_map[(d_high, d_low)],
                alternative="greater",
            ),
            "pred_low_gt_pred_high_on_real_low_spearman": _safe_wilcoxon(
                per_drug_sp_map[(d_low, d_low)],
                per_drug_sp_map[(d_high, d_low)],
                alternative="greater",
            ),
        }
        if include_l2_wilcoxon:
            tests["pred_high_lt_pred_low_on_real_high_l2_dist"] = _safe_wilcoxon(
                per_drug_l2_map[(d_high, d_high)],
                per_drug_l2_map[(d_low, d_high)],
                alternative="less",
            )
            tests["pred_low_lt_pred_high_on_real_low_l2_dist"] = _safe_wilcoxon(
                per_drug_l2_map[(d_low, d_low)],
                per_drug_l2_map[(d_high, d_low)],
                alternative="less",
            )
        return {"matrix": matrix, "paired_dose_specificity_tests": tests}

    # Mode 1: per-dose col_then_row_zscore on real (all Tahoe drugs), row_robust_zscore on pred.
    pred_row_z = {d: row_robust_zscore_matrix(pred_by_dose[d], eps=eps) for d in dose_list}
    real_m1: dict[float, np.ndarray] = {}
    for d in dose_list:
        r_all = np.asarray(real_all_by_dose[d], dtype=np.float64)
        c_med, c_sc, c_cst = _fit_column_robust_params(r_all, eps=eps)
        r_col = _standardize_columns_with_params(r_all, c_med, c_sc, c_cst)
        r_panel = r_col[np.asarray(real_panel_row_indices[d], dtype=np.int64)]
        real_m1[d] = row_robust_zscore_matrix(r_panel, eps=eps)

    # Mode 2: ONE pooled per-gene column transform across all real drug-dose rows.
    real_pooled_all = np.concatenate(
        [np.asarray(real_all_by_dose[d], dtype=np.float64) for d in dose_list], axis=0
    )
    pool_r_med, pool_r_sc, pool_r_cst = _fit_column_robust_params(real_pooled_all, eps=eps)
    real_m2_unscaled: dict[float, np.ndarray] = {}
    real_m2_row_z: dict[float, np.ndarray] = {}
    for d in dose_list:
        r_panel_raw = np.asarray(real_all_by_dose[d], dtype=np.float64)[
            np.asarray(real_panel_row_indices[d], dtype=np.int64)
        ]
        r_col = _standardize_columns_with_params(r_panel_raw, pool_r_med, pool_r_sc, pool_r_cst)
        real_m2_unscaled[d] = r_col
        real_m2_row_z[d] = row_robust_zscore_matrix(r_col, eps=eps)

    # Pooled per-gene column transform for pred (unscaled rows preserve relative dose amplitude!).
    pred_pooled_all = np.concatenate(
        [np.asarray(pred_by_dose[d], dtype=np.float64) for d in dose_list], axis=0
    )
    pool_p_med, pool_p_sc, pool_p_cst = _fit_column_robust_params(pred_pooled_all, eps=eps)
    pred_m2_unscaled = {
        d: _standardize_columns_with_params(
            np.asarray(pred_by_dose[d], dtype=np.float64), pool_p_med, pool_p_sc, pool_p_cst
        )
        for d in dose_list
    }

    return {
        "n_panel_drugs": int(pred_by_dose[dose_list[0]].shape[0]),
        "n_genes": int(pred_by_dose[dose_list[0]].shape[1]),
        "n_real_pooled_drug_dose_rows": int(real_pooled_all.shape[0]),
        "per_dose_col_then_row_zscore": _eval_3x3(pred_row_z, real_m1, include_l2_wilcoxon=False),
        "pooled_across_doses_col_then_row_zscore": _eval_3x3(
            pred_row_z, real_m2_row_z, include_l2_wilcoxon=False
        ),
        "pooled_across_doses_col_zscore_unscaled_rows": _eval_3x3(
            pred_m2_unscaled, real_m2_unscaled, include_l2_wilcoxon=True
        ),
    }


def score_stage1_w_bar_decoupled_szalai(
    w_bar: Mapping[str, float],
    anchors: Mapping[str, Mapping[str, Any]],
    *,
    eps_cos: float = COSINE_EPS,
) -> dict[str, dict[str, float]]:
    """Score Stage 1 ``w_bar`` on 3 Szalai axes using frozen v0.1 ``tahoe_solid`` scales."""
    w_upper = {str(g).upper(): float(v) for g, v in w_bar.items() if math.isfinite(v)}
    norm_w = w_bar_l2_norm(w_upper)

    axis_defs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "szalai_combined": (SZALAI_STRESS_UP, SZALAI_PROLIF_DOWN),
        "acute_stress_z": (SZALAI_STRESS_UP, ()),
        "prolif_arrest_z": ((), SZALAI_PROLIF_DOWN),
    }
    out: dict[str, dict[str, float]] = {}
    for ax_name, (up_genes, down_genes) in axis_defs.items():
        anc = anchors[ax_name]
        dot = sum(w_upper.get(g, 0.0) for g in up_genes) - sum(
            w_upper.get(g, 0.0) for g in down_genes
        )
        norm_v = math.sqrt(float(len(up_genes) + len(down_genes)))
        raw_cos = float(max(-1.0, min(1.0, dot / (norm_w * norm_v + eps_cos))))
        ref_med = float(anc["ref_median"])
        ref_scale = float(anc["ref_scale"])
        z_val = (raw_cos - ref_med) / ref_scale
        out[ax_name] = {"raw_cosine": _safe_float(raw_cos), "z": _safe_float(z_val)}
    return out


# ---------------------------------------------------------------------------
# Stage 5: --stage analyze (100% CPU, --offline capable, Zero-Modal/Zero-Torch)
# ---------------------------------------------------------------------------


def _load_ensg_to_hgnc_map(gene_metadata_parquet_path: Path) -> dict[str, str]:
    import pyarrow.parquet as pq

    if not gene_metadata_parquet_path.is_file():
        raise FileNotFoundError(
            f"Missing Tahoe gene_metadata.parquet: {gene_metadata_parquet_path}"
        )
    gm_table = pq.read_table(
        gene_metadata_parquet_path, columns=["gene_symbol", "ensembl_id"], use_threads=False
    )
    ensg_to_hgnc: dict[str, str] = {}
    for sym_raw, ensg_raw in zip(
        gm_table["gene_symbol"].to_pylist(),
        gm_table["ensembl_id"].to_pylist(),
        strict=True,
    ):
        if sym_raw and ensg_raw:
            ensg_clean = str(ensg_raw).strip().upper().split(".")[0]
            sym_clean = str(sym_raw).strip().upper()
            if ensg_clean and sym_clean:
                ensg_to_hgnc.setdefault(ensg_clean, sym_clean)
    return ensg_to_hgnc


def _map_replogle_dataset_to_vocab(
    rep_ds: Any,
    target_genes: Sequence[str],
    ensg_to_hgnc: Mapping[str, str],
    *,
    mode: str = "direct_plus_ensg",
) -> dict[str, Any]:
    """Map Replogle bulk ``var`` columns onto ``target_genes`` (merging duplicates by mean)."""
    target_upper = [str(g).strip().upper() for g in target_genes]
    target_to_idx = {g: i for i, g in enumerate(target_upper)}

    target_cols_by_sym: dict[str, list[int]] = {}
    n_direct = 0
    n_ensg = 0
    n_unmapped = 0
    for j, (raw_sym, raw_ensg) in enumerate(
        zip(rep_ds.var_genes, rep_ds.var_ensembl_ids, strict=True)
    ):
        sym = str(raw_sym).strip().upper()
        if sym in target_to_idx:
            target_cols_by_sym.setdefault(sym, []).append(j)
            n_direct += 1
        elif mode == "direct_plus_ensg":
            ensg_clean = str(raw_ensg).strip().upper().split(".")[0]
            mapped_sym = ensg_to_hgnc.get(ensg_clean)
            if mapped_sym is not None and mapped_sym in target_to_idx:
                target_cols_by_sym.setdefault(mapped_sym, []).append(j)
                n_ensg += 1
            else:
                n_unmapped += 1
        else:
            n_unmapped += 1

    # Preserve exact decoder vocabulary column order for deterministic alignment.
    aligned_symbols = [g for g in target_upper if g in target_cols_by_sym]
    decoder_col_indices = np.asarray([target_to_idx[g] for g in aligned_symbols], dtype=np.int64)
    n_obs = int(rep_ds.matrix_f32.shape[0])
    n_aligned = len(aligned_symbols)
    mat_aligned = np.empty((n_obs, n_aligned), dtype=np.float64)
    dup_merged: list[str] = []
    for out_j, sym in enumerate(aligned_symbols):
        src_cols = target_cols_by_sym[sym]
        if len(src_cols) == 1:
            mat_aligned[:, out_j] = rep_ds.matrix_f32[:, src_cols[0]].astype(np.float64)
        else:
            dup_merged.append(sym)
            mat_aligned[:, out_j] = np.mean(
                rep_ds.matrix_f32[:, src_cols].astype(np.float64), axis=1
            )

    return {
        "mode": mode,
        "dataset_name": str(rep_ds.dataset_name),
        "perturbed_genes": tuple(rep_ds.perturbed_genes),
        "pert_to_row": {str(g).upper(): i for i, g in enumerate(rep_ds.perturbed_genes)},
        "aligned_genes": tuple(aligned_symbols),
        "decoder_col_indices": decoder_col_indices,
        "matrix_f64": mat_aligned,
        "mapping_audit": {
            "mode": mode,
            "n_obs_unique_perturbed_genes": int(rep_ds.n_obs_unique_genes),
            "n_var_raw": int(rep_ds.n_var_raw),
            "n_var_unique_after_h5ad_dedup": int(rep_ds.n_var_unique_genes),
            "n_var_duplicate_symbols_merged_in_h5ad": int(rep_ds.n_var_duplicate_symbols_merged),
            "n_direct_matched": int(n_direct),
            "n_ensg_remapped": int(n_ensg),
            "n_unmapped": int(n_unmapped),
            "n_aligned_unique_genes": int(n_aligned),
            "post_remap_duplicate_symbols_merged": sorted(dup_merged),
            "n_raw_nonfinite_sanitized_to_zero": int(rep_ds.n_raw_nonfinite_entries),
            "n_raw_nan_entries": int(rep_ds.n_raw_nan_entries),
            "n_raw_inf_entries": int(rep_ds.n_raw_inf_entries),
            "raw_nonfinite_gene_counts": dict(rep_ds.nonfinite_gene_counts),
        },
    }


def _reconstruct_v2_g2_profiles(
    *,
    manifest: Mapping[str, Any],
    output_records: Sequence[Mapping[str, Any]],
    assets: Mapping[str, Any],
    rpe1_npz: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Reconstruct Stage 1 consensus + pure-NumPy Stage 2 profiles with strict assay isolation.

    Enforces:
    - ``decoders/rpe1`` ONLY for ``b1_rpe1_crispr``
    - ``decoders/k562`` ONLY for ``b1_k562_crispr`` & ``b2a_dual_crispr_*``
    - ``decoders/tahoe`` ONLY for ``b2b_dual_drug_*``, ``c_dose_*``, ``c_format_control_5_0_uM``
    - ZERO Stage 2 decoding on ``b1_rpe1_drug_stage1_only`` (``decoder_name == "none_stage1_only"``)
    """
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    rpe1_genes = tuple(str(g).strip().upper() for g in assets["rpe1_genes"])
    k562_genes = tuple(str(g).strip().upper() for g in k562_ds.genes)
    tahoe_genes = tuple(str(g).strip().upper() for g in tahoe_ds.genes)
    if tuple(str(g).strip().upper() for g in rpe1_npz["rpe1_genes"].tolist()) != rpe1_genes:
        raise ValueError("rpe1_controls.npz rpe1_genes does not match decoders/rpe1 vocabulary")

    decoders = assets["decoders"]
    mean_deltas = assets["mean_deltas"]

    vocab_sets: dict[str, frozenset[str]] = {
        "rpe1_crispr": frozenset(rpe1_genes),
        "k562_crispr": frozenset(k562_genes),
        "rpe1_renorm": frozenset(tahoe_genes),
        "tahoe_native": frozenset(tahoe_genes),
    }

    rpe1_ctrl_mat = np.asarray(rpe1_npz["ctrl_matrix"], dtype=np.float32)
    rpe1_base_mat = np.asarray(rpe1_npz["baseline_matrix"], dtype=np.float32)

    ctrl_base_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_ctrl_base(branch: str, cell_idx: int) -> tuple[np.ndarray, np.ndarray]:
        key = (branch, int(cell_idx))
        if key not in ctrl_base_cache:
            if branch == "rpe1_crispr":
                ctrl = rpe1_ctrl_mat[cell_idx]
                base = rpe1_base_mat[cell_idx]
            elif branch == "k562_crispr":
                ctrl = k562_ds.expression_matrix[cell_idx]
                base = compute_mean_shift_baseline(ctrl, k562_genes, mean_deltas["k562"])
            elif branch == "tahoe_native":
                ctrl = tahoe_ds.expression_matrix[cell_idx]
                base = compute_mean_shift_baseline(ctrl, tahoe_genes, mean_deltas["tahoe"])
            else:
                raise ValueError(f"Stage 2 ctrl/base requested for unsupported branch {branch!r}")
            ctrl_base_cache[key] = (ctrl, base)
        return ctrl_base_cache[key]

    allowed_subgate_decoders: dict[str, str] = {
        "b1_rpe1_crispr": "rpe1",
        "b1_k562_crispr": "k562",
        "b1_rpe1_drug_stage1_only": "none_stage1_only",
        "b2a_dual_crispr_forward": "k562",
        "b2a_dual_crispr_reverse": "k562",
        "b2b_dual_drug_forward": "tahoe",
        "b2b_dual_drug_reverse": "tahoe",
        "c_dose_0_05_uM": "tahoe",
        "c_dose_0_5_uM": "tahoe",
        "c_dose_5_0_uM": "tahoe",
        "c_format_control_5_0_uM": "tahoe",
    }

    # Index records by (task_id, prompt_sha256) strictly requiring error is None.
    rec_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    n_errors = 0
    for rec in output_records:
        if rec.get("error") is not None:
            n_errors += 1
            continue
        rec_by_key[(str(rec["task_id"]), str(rec["prompt_sha256"]))] = rec

    # Group manifest tasks by (subgate, item_key).
    grouped_tasks: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for task in manifest["tasks"]:
        subgate = str(task["subgate"])
        if subgate in {"b1_rpe1_crispr", "b1_k562_crispr"}:
            item_key = str(task["gene_symbol"]).strip().upper()
        elif subgate in {
            "b1_rpe1_drug_stage1_only",
            "c_dose_0_05_uM",
            "c_dose_0_5_uM",
            "c_dose_5_0_uM",
            "c_format_control_5_0_uM",
        }:
            item_key = str(task["panel_key"]).strip().lower()
        elif subgate in {
            "b2a_dual_crispr_forward",
            "b2a_dual_crispr_reverse",
            "b2b_dual_drug_forward",
            "b2b_dual_drug_reverse",
        }:
            item_key = str(task["pair_id"])
        else:
            raise ValueError(f"Unexpected subgate {subgate!r}")
        grouped_tasks.setdefault((subgate, item_key), []).append(task)

    profiles: dict[str, dict[str, dict[str, Any]]] = {}
    n_tasks_matched = 0
    total_word_tokens = 0
    total_syntax_valid = 0
    total_vocab_valid = 0
    total_gen_tokens = 0
    n_stage2_decoded_tasks = 0
    n_stage1_only_tasks = 0
    decoder_usage_by_subgate: dict[str, set[str]] = {}

    for (subgate, item_key), group in sorted(grouped_tasks.items()):
        group_sorted = sorted(group, key=lambda t: int(t["repeat_idx"]))
        expected_dec = allowed_subgate_decoders[subgate]
        rep_lists: list[tuple[list[str], list[str]]] = []
        rep_ordered_signed: list[list[str]] = []
        rep_weights: list[dict[str, float]] = []
        rep_n_unique_degs: list[int] = []
        rep_n_up: list[int] = []
        rep_n_down: list[int] = []
        rep_res_list: list[np.ndarray] = []
        rep_lfc_list: list[np.ndarray] = []
        rep_base_lfc_list: list[np.ndarray] = []

        for task in group_sorted:
            t_key = (str(task["task_id"]), str(task["prompt_sha256"]))
            if t_key not in rec_by_key:
                raise RuntimeError(
                    f"Missing completed GPU record for task_id={task['task_id']!r}"
                )
            rec = rec_by_key[t_key]
            n_tasks_matched += 1
            branch = str(task["branch"])
            dec_name = str(task["decoder_name"])
            if dec_name != expected_dec:
                raise ValueError(
                    f"Decoder contract violation on {task['task_id']!r}: "
                    f"got {dec_name!r}, expected {expected_dec!r}"
                )
            decoder_usage_by_subgate.setdefault(subgate, set()).add(dec_name)

            raw_text = str(rec.get("raw_text") or "")
            total_gen_tokens += int(rec.get("generated_token_count", 0))
            vocab = vocab_sets[branch]
            up, down, st = parse_and_dedup_stage1(raw_text, vocab)
            total_word_tokens += int(st["n_total_tokens"])
            total_syntax_valid += int(st["n_syntax_valid"])
            total_vocab_valid += int(st["n_vocab_valid"])

            rep_lists.append((up, down))
            rep_ordered_signed.append(parse_and_dedup_stage1_ordered(raw_text, vocab))
            rep_weights.append(compute_stage1_reciprocal_weights(up, down))
            rep_n_unique_degs.append(len(up) + len(down))
            rep_n_up.append(len(up))
            rep_n_down.append(len(down))

            if dec_name == "none_stage1_only":
                if subgate != "b1_rpe1_drug_stage1_only":
                    raise ValueError(f"Unexpected stage1_only decoder on {subgate!r}")
                n_stage1_only_tasks += 1
                continue

            n_stage2_decoded_tasks += 1
            c_idx = int(task["cell_idx"])
            ctrl_expr, baseline = _get_ctrl_base(branch, c_idx)
            native_genes = (
                rpe1_genes
                if dec_name == "rpe1"
                else (k562_genes if dec_name == "k562" else tahoe_genes)
            )
            pred_raw, _ = decoders[dec_name].reconstruct(
                (up, down), native_genes, ctrl_expr, baseline
            )
            pred_expr = np.maximum(np.float32(0.0), pred_raw)
            res_delta = pred_expr.astype(np.float64) - baseline.astype(np.float64)
            pred_lfc = pred_expr.astype(np.float64) - ctrl_expr.astype(np.float64)
            base_lfc = baseline.astype(np.float64) - ctrl_expr.astype(np.float64)
            rep_res_list.append(res_delta)
            rep_lfc_list.append(pred_lfc)
            rep_base_lfc_list.append(base_lfc)

        w_bar, pi = aggregate_stage1_consensus(rep_lists)
        ranked_signed = consensus_to_ranked_signed_tokens(w_bar)
        has_s2 = len(rep_res_list) > 0
        rep_res_arr = np.stack(rep_res_list, axis=0) if has_s2 else None
        rep_lfc_arr = np.stack(rep_lfc_list, axis=0) if has_s2 else None
        rep_base_arr = np.stack(rep_base_lfc_list, axis=0) if has_s2 else None

        profiles.setdefault(subgate, {})[item_key] = {
            "subgate": subgate,
            "item_key": item_key,
            "task_meta": dict(group_sorted[0]),
            "n_repeats": len(group_sorted),
            "decoder_name": expected_dec,
            "w_bar": w_bar,
            "pi": pi,
            "pi_mean": float(np.mean(list(pi.values()))) if pi else 0.0,
            "ranked_signed": ranked_signed,
            "w_bar_l2_norm": w_bar_l2_norm(w_bar),
            "rep_lists": rep_lists,
            "rep_ordered_signed": rep_ordered_signed,
            "rep_weights": rep_weights,
            "rep_n_unique_degs": rep_n_unique_degs,
            "mean_n_unique_degs": float(np.mean(rep_n_unique_degs)),
            "mean_n_up": float(np.mean(rep_n_up)),
            "mean_n_down": float(np.mean(rep_n_down)),
            "rep_residual_deltas": rep_res_arr,
            "rep_predicted_lfcs": rep_lfc_arr,
            "mean_residual_delta": (
                np.mean(rep_res_arr, axis=0) if rep_res_arr is not None else None
            ),
            "mean_predicted_lfc": (
                np.mean(rep_lfc_arr, axis=0) if rep_lfc_arr is not None else None
            ),
            "mean_baseline_lfc": (
                np.mean(rep_base_arr, axis=0) if rep_base_arr is not None else None
            ),
        }

    return {
        "profiles": profiles,
        "vocabs": {
            "rpe1": rpe1_genes,
            "k562": k562_genes,
            "tahoe": tahoe_genes,
        },
        "reconstruction_audit": {
            "n_manifest_tasks": len(manifest["tasks"]),
            "n_tasks_matched": int(n_tasks_matched),
            "n_error_records_ignored": int(n_errors),
            "n_stage2_decoded_tasks": int(n_stage2_decoded_tasks),
            "n_stage1_only_tasks": int(n_stage1_only_tasks),
            "b1_rpe1_drug_stage1_only_stage2_decoded": False,
            "decoder_usage_by_subgate": {
                k: sorted(v) for k, v in sorted(decoder_usage_by_subgate.items())
            },
            "total_generated_tokens": int(total_gen_tokens),
            "total_word_tokens_parsed": int(total_word_tokens),
            "syntax_valid_rate": (
                float(total_syntax_valid / total_word_tokens) if total_word_tokens > 0 else 0.0
            ),
            "vocab_valid_rate": (
                float(total_vocab_valid / total_word_tokens) if total_word_tokens > 0 else 0.0
            ),
        },
    }


def _evaluate_context_vs_replogle(
    *,
    genes_ordered: Sequence[str],
    pred_profiles: Mapping[str, Mapping[str, Any]],
    rep_mapped: Mapping[str, Any],
    vocab_genes: Sequence[str],
    include_per_gene: bool = True,
) -> dict[str, Any]:
    """Evaluate 30 CRISPRi predictions against experimental Replogle bulk Z-scores."""
    dec_cols = rep_mapped["decoder_col_indices"]
    pert_to_row = rep_mapped["pert_to_row"]
    aligned_genes = rep_mapped["aligned_genes"]
    aligned_to_col = {g: i for i, g in enumerate(aligned_genes)}
    vocab_to_col = {g: i for i, g in enumerate(vocab_genes)}
    rep_mat = rep_mapped["matrix_f64"]

    k = len(genes_ordered)
    g_meas = int(dec_cols.size)
    p_res = np.empty((k, g_meas), dtype=np.float64)
    p_lfc = np.empty((k, g_meas), dtype=np.float64)
    p_base = np.empty((k, g_meas), dtype=np.float64)
    z_real = np.empty((k, g_meas), dtype=np.float64)

    for i, gene in enumerate(genes_ordered):
        prof = pred_profiles[gene]
        p_res[i] = prof["mean_residual_delta"][dec_cols]
        p_lfc[i] = prof["mean_predicted_lfc"][dec_cols]
        p_base[i] = prof["mean_baseline_lfc"][dec_cols]
        if gene not in pert_to_row:
            raise KeyError(
                f"Gate B1 gene {gene!r} missing from Replogle {rep_mapped['dataset_name']}"
            )
        z_real[i] = rep_mat[pert_to_row[gene]]

    # Intra-context PDS on residual_delta, row-robust-Z (scale-matched L1), and centered LFC.
    pds_res_cos = compute_pds_matrix(p_res, z_real, metric="cosine")
    pds_res_l1 = compute_pds_matrix(p_res, z_real, metric="l1")
    p_res_row_z = row_robust_zscore_matrix(p_res)
    z_real_row_z = row_robust_zscore_matrix(z_real)
    pds_res_row_z_cos = compute_pds_matrix(p_res_row_z, z_real_row_z, metric="cosine")
    pds_res_row_z_l1 = compute_pds_matrix(p_res_row_z, z_real_row_z, metric="l1")

    p_lfc_c = p_lfc - np.mean(p_lfc, axis=0, keepdims=True)
    z_real_c = z_real - np.mean(z_real, axis=0, keepdims=True)
    pds_lfc_c_cos = compute_pds_matrix(p_lfc_c, z_real_c, metric="cosine")
    pds_lfc_c_l1 = compute_pds_matrix(p_lfc_c, z_real_c, metric="l1")

    # Collapsed zero-residual chance check (= 0.5000 exact).
    zero_mat = np.zeros_like(p_res)
    collapsed_cos = compute_pds_matrix(zero_mat, z_real, metric="cosine")
    collapsed_l1 = compute_pds_matrix(zero_mat, z_real, metric="l1")

    # Per-gene DES, delta-Spearman, and delta-Pearson vs trivial mean_delta_global baseline.
    per_gene_rows: list[dict[str, Any]] = []
    res_sp_full: list[float] = []
    res_pe_full: list[float] = []
    res_sp_150: list[float] = []
    res_pe_150: list[float] = []
    res_sp_300: list[float] = []
    res_pe_300: list[float] = []
    lfc_sp_full: list[float] = []
    lfc_pe_full: list[float] = []
    lfc_sp_150: list[float] = []
    lfc_pe_150: list[float] = []
    lfc_sp_300: list[float] = []
    lfc_pe_300: list[float] = []
    base_sp_full: list[float] = []
    base_pe_full: list[float] = []
    base_sp_150: list[float] = []
    base_pe_150: list[float] = []
    base_sp_300: list[float] = []
    base_pe_300: list[float] = []

    des_res_sc100: list[float] = []
    des_res_sc150: list[float] = []
    des_res_nz150: list[float] = []
    des_res_cov150: list[float] = []
    des_res_j150: list[float] = []
    des_lfc_sc100: list[float] = []
    des_lfc_sc150: list[float] = []
    des_lfc_j150: list[float] = []

    self_res_vals: list[float] = []
    self_lfc_vals: list[float] = []
    self_real_vals: list[float] = []
    self_w_bar_vals: list[float] = []
    self_missing_from_vocab: list[str] = []
    self_emitted_any = 0
    self_emitted_neg = 0
    self_rep_neg_rates: list[float] = []

    idx_all = np.arange(g_meas, dtype=np.int64)
    for i, gene in enumerate(genes_ordered):
        prof = pred_profiles[gene]
        zr = z_real[i]
        pr = p_res[i]
        pl = p_lfc[i]
        pb = p_base[i]

        order_deg = np.lexsort((idx_all, -np.abs(zr)))
        top150 = order_deg[:150]
        top300 = order_deg[:300]

        r_sf, r_pf = _safe_spearman(pr, zr), _safe_pearson(pr, zr)
        r_s150 = _safe_spearman(pr[top150], zr[top150])
        r_p150 = _safe_pearson(pr[top150], zr[top150])
        r_s300 = _safe_spearman(pr[top300], zr[top300])
        r_p300 = _safe_pearson(pr[top300], zr[top300])

        l_sf, l_pf = _safe_spearman(pl, zr), _safe_pearson(pl, zr)
        l_s150 = _safe_spearman(pl[top150], zr[top150])
        l_p150 = _safe_pearson(pl[top150], zr[top150])
        l_s300 = _safe_spearman(pl[top300], zr[top300])
        l_p300 = _safe_pearson(pl[top300], zr[top300])

        b_sf, b_pf = _safe_spearman(pb, zr), _safe_pearson(pb, zr)
        b_s150 = _safe_spearman(pb[top150], zr[top150])
        b_p150 = _safe_pearson(pb[top150], zr[top150])
        b_s300 = _safe_spearman(pb[top300], zr[top300])
        b_p300 = _safe_pearson(pb[top300], zr[top300])

        res_sp_full.append(r_sf)
        res_pe_full.append(r_pf)
        res_sp_150.append(r_s150)
        res_pe_150.append(r_p150)
        res_sp_300.append(r_s300)
        res_pe_300.append(r_p300)
        lfc_sp_full.append(l_sf)
        lfc_pe_full.append(l_pf)
        lfc_sp_150.append(l_s150)
        lfc_pe_150.append(l_p150)
        lfc_sp_300.append(l_s300)
        lfc_pe_300.append(l_p300)
        base_sp_full.append(b_sf)
        base_pe_full.append(b_pf)
        base_sp_150.append(b_s150)
        base_pe_150.append(b_p150)
        base_sp_300.append(b_s300)
        base_pe_300.append(b_p300)

        des_r = compute_des_vs_reference(pr, zr, top_k_list=(100, 150))
        des_l = compute_des_vs_reference(pl, zr, top_k_list=(100, 150))
        des_res_sc100.append(des_r["sign_concordance_top100"])
        des_res_sc150.append(des_r["sign_concordance_top150"])
        des_res_nz150.append(des_r["nonzero_pred_sign_concordance_top150"])
        des_res_cov150.append(des_r["pred_nonzero_coverage_top150"])
        des_res_j150.append(des_r["signed_top150_deg_jaccard"])
        des_lfc_sc100.append(des_l["sign_concordance_top100"])
        des_lfc_sc150.append(des_l["sign_concordance_top150"])
        des_lfc_j150.append(des_l["signed_top150_deg_jaccard"])

        # Self-target knockdown audit on full native decoder vocab (some targets absent from vocab).
        v_col = vocab_to_col.get(gene)
        if v_col is not None:
            s_res: float | None = float(prof["mean_residual_delta"][v_col])
            s_lfc: float | None = float(prof["mean_predicted_lfc"][v_col])
            s_w: float | None = float(prof["w_bar"].get(gene, 0.0))
            self_res_vals.append(s_res)
            self_lfc_vals.append(s_lfc)
            self_w_bar_vals.append(s_w)
            if s_w != 0.0:
                self_emitted_any += 1
            if s_w < 0.0:
                self_emitted_neg += 1
            rep_neg = sum(1 for rw in prof["rep_weights"] if rw.get(gene, 0.0) < 0.0) / float(
                max(1, len(prof["rep_weights"]))
            )
            self_rep_neg_rates.append(rep_neg)
        else:
            s_res = None
            s_lfc = None
            s_w = None
            self_missing_from_vocab.append(gene)
        a_col = aligned_to_col.get(gene)
        s_real = float(zr[a_col]) if a_col is not None else None
        if s_real is not None:
            self_real_vals.append(s_real)

        if include_per_gene:
            per_gene_rows.append(
                {
                    "gene": gene,
                    "pathway": str(prof["task_meta"].get("pathway") or ""),
                    "pds_res_cos": _safe_float(pds_res_cos["per_perturbation_pds"][i]),
                    "res_spearman_full": _safe_float(r_sf),
                    "res_spearman_top150": _safe_float(r_s150),
                    "lfc_spearman_full": _safe_float(l_sf),
                    "lfc_spearman_top150": _safe_float(l_s150),
                    "baseline_spearman_top150": _safe_float(b_s150),
                    "des_res_sign_concordance_top150": _safe_float(
                        des_r["sign_concordance_top150"]
                    ),
                    "des_res_signed_top150_jaccard": _safe_float(
                        des_r["signed_top150_deg_jaccard"]
                    ),
                    "self_target_in_decoder_vocab": v_col is not None,
                    "self_target_residual_delta": (
                        _safe_float(s_res) if s_res is not None else None
                    ),
                    "self_target_predicted_lfc": (
                        _safe_float(s_lfc) if s_lfc is not None else None
                    ),
                    "self_target_w_bar": _safe_float(s_w) if s_w is not None else None,
                    "self_target_real_z": _safe_float(s_real) if s_real is not None else None,
                }
            )

    def _strip_per_pert(d: Mapping[str, Any]) -> dict[str, Any]:
        return {k_i: v_i for k_i, v_i in d.items() if k_i != "per_perturbation_pds"}

    out: dict[str, Any] = {
        "n_genes_evaluated": k,
        "n_measured_vocab_genes": g_meas,
        "pds": {
            "residual_delta_cosine": _strip_per_pert(pds_res_cos),
            "residual_delta_l1": _strip_per_pert(pds_res_l1),
            "row_robust_z_residual_delta_cosine": _strip_per_pert(pds_res_row_z_cos),
            "row_robust_z_residual_delta_l1": _strip_per_pert(pds_res_row_z_l1),
            "unit_scale_note": (
                "Raw L1 compares log1p CellGemma deltas (~0.05) against standardized Replogle "
                "Z-scores (~1.0), so unstandardized L1 is dominated by ||Z_real||_1. "
                "Scale-invariant cosine PDS and row-robust-Z PDS remove this unit mismatch."
            ),
            "panel_centered_predicted_lfc_cosine": _strip_per_pert(pds_lfc_c_cos),
            "panel_centered_predicted_lfc_l1": _strip_per_pert(pds_lfc_c_l1),
            "collapsed_zero_residual_chance_check": {
                "pds_cosine": _safe_float(collapsed_cos["mean_pds"]),
                "pds_l1": _safe_float(collapsed_l1["mean_pds"]),
                "pairwise_auroc": _safe_float(collapsed_cos["pairwise_auroc"]),
            },
        },
        "des": {
            "residual_delta": {
                "sign_concordance_top100": _summarize_scalar_stats(des_res_sc100),
                "sign_concordance_top150": _summarize_scalar_stats(des_res_sc150),
                "nonzero_pred_sign_concordance_top150": _summarize_scalar_stats(des_res_nz150),
                "pred_nonzero_coverage_top150": _summarize_scalar_stats(des_res_cov150),
                "signed_top150_deg_jaccard": _summarize_scalar_stats(des_res_j150),
            },
            "predicted_lfc": {
                "sign_concordance_top100": _summarize_scalar_stats(des_lfc_sc100),
                "sign_concordance_top150": _summarize_scalar_stats(des_lfc_sc150),
                "signed_top150_deg_jaccard": _summarize_scalar_stats(des_lfc_j150),
            },
        },
        "delta_correlations": {
            "residual_delta": {
                "spearman_full": _summarize_scalar_stats(res_sp_full),
                "pearson_full": _summarize_scalar_stats(res_pe_full),
                "spearman_top150_exp_degs": _summarize_scalar_stats(res_sp_150),
                "pearson_top150_exp_degs": _summarize_scalar_stats(res_pe_150),
                "spearman_top300_exp_degs": _summarize_scalar_stats(res_sp_300),
                "pearson_top300_exp_degs": _summarize_scalar_stats(res_pe_300),
            },
            "predicted_lfc": {
                "spearman_full": _summarize_scalar_stats(lfc_sp_full),
                "pearson_full": _summarize_scalar_stats(lfc_pe_full),
                "spearman_top150_exp_degs": _summarize_scalar_stats(lfc_sp_150),
                "pearson_top150_exp_degs": _summarize_scalar_stats(lfc_pe_150),
                "spearman_top300_exp_degs": _summarize_scalar_stats(lfc_sp_300),
                "pearson_top300_exp_degs": _summarize_scalar_stats(lfc_pe_300),
            },
            "mean_delta_global_trivial_baseline": {
                "spearman_full": _summarize_scalar_stats(base_sp_full),
                "pearson_full": _summarize_scalar_stats(base_pe_full),
                "spearman_top150_exp_degs": _summarize_scalar_stats(base_sp_150),
                "pearson_top150_exp_degs": _summarize_scalar_stats(base_pe_150),
                "spearman_top300_exp_degs": _summarize_scalar_stats(base_sp_300),
                "pearson_top300_exp_degs": _summarize_scalar_stats(base_pe_300),
            },
            "wilcoxon_vs_mean_delta_global_baseline": {
                "predicted_lfc_gt_baseline_spearman_full": _safe_wilcoxon(
                    lfc_sp_full, base_sp_full, alternative="greater"
                ),
                "predicted_lfc_gt_baseline_spearman_top150": _safe_wilcoxon(
                    lfc_sp_150, base_sp_150, alternative="greater"
                ),
                "predicted_lfc_gt_baseline_pearson_top150": _safe_wilcoxon(
                    lfc_pe_150, base_pe_150, alternative="greater"
                ),
                "residual_delta_gt_baseline_spearman_full": _safe_wilcoxon(
                    res_sp_full, base_sp_full, alternative="greater"
                ),
                "residual_delta_gt_baseline_spearman_top150": _safe_wilcoxon(
                    res_sp_150, base_sp_150, alternative="greater"
                ),
                "residual_delta_gt_zero_spearman_top150": _safe_wilcoxon(
                    res_sp_150, None, alternative="greater"
                ),
            },
        },
        "self_target_knockdown_audit": {
            "n_targets": k,
            "n_targets_in_decoder_vocab": len(self_res_vals),
            "targets_missing_from_decoder_vocab": sorted(self_missing_from_vocab),
            "n_targets_in_measured_replogle_vocab": len(self_real_vals),
            "predicted_residual_delta": _summarize_scalar_stats(self_res_vals),
            "predicted_lfc": _summarize_scalar_stats(self_lfc_vals),
            "real_replogle_z": _summarize_scalar_stats(self_real_vals),
            "stage1_w_bar": _summarize_scalar_stats(self_w_bar_vals),
            "frac_predicted_residual_delta_negative": (
                _safe_float(np.mean(np.asarray(self_res_vals) < 0.0)) if self_res_vals else 0.0
            ),
            "frac_predicted_lfc_negative": (
                _safe_float(np.mean(np.asarray(self_lfc_vals) < 0.0)) if self_lfc_vals else 0.0
            ),
            "stage1_emission_rate_any_sign": (
                _safe_float(self_emitted_any / float(len(self_res_vals)))
                if self_res_vals
                else 0.0
            ),
            "stage1_negative_sign_rate": (
                _safe_float(self_emitted_neg / float(len(self_res_vals)))
                if self_res_vals
                else 0.0
            ),
            "stage1_mean_per_repeat_negative_rate": (
                _safe_float(np.mean(self_rep_neg_rates)) if self_rep_neg_rates else 0.0
            ),
        },
    }
    if include_per_gene:
        out["per_gene_audit"] = per_gene_rows
    return out


def _analyze_gate_b1(
    *,
    profiles: Mapping[str, Mapping[str, Mapping[str, Any]]],
    vocabs: Mapping[str, Sequence[str]],
    v2_cache: Path,
) -> dict[str, Any]:
    """Run Gate B1 (Non-tumor RPE1 vs K562 vs Replogle 2022 + Stage-1-only RPE1 drug probe)."""
    t0 = time.perf_counter()
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_v2_gates_cpu as v2cpu

    rep_dir = v2_cache / "replogle"
    rpe1_norm_path = rep_dir / RPE1_NORM_BULK_FILENAME
    k562_norm_path = rep_dir / K562_NORM_BULK_FILENAME
    gene_meta_path = v2_cache / "tahoe_meta" / "gene_metadata.parquet"

    rep_rpe1_raw = v2cpu.read_replogle_h5ad(rpe1_norm_path, dataset_name="rpe1_normalized_bulk_01")
    rep_k562_raw = v2cpu.read_replogle_h5ad(
        k562_norm_path, dataset_name="K562_essential_normalized_bulk_01"
    )
    ensg_to_hgnc = _load_ensg_to_hgnc_map(gene_meta_path)

    rpe1_vocab = list(vocabs["rpe1"])
    k562_vocab = list(vocabs["k562"])
    if rpe1_vocab != k562_vocab:
        raise ValueError("Expected identical 18,238 gene ordering between rpe1 and k562 decoders")

    genes_30 = [g for g, _pw in GATE_B1_GENES_WITH_PATHWAY]
    rpe1_profs = profiles["b1_rpe1_crispr"]
    k562_profs = profiles["b1_k562_crispr"]

    # Primary mapping: direct + ENSG remap; Secondary sensitivity: direct-symbol-only.
    rep_rpe1_ensg = _map_replogle_dataset_to_vocab(
        rep_rpe1_raw, rpe1_vocab, ensg_to_hgnc, mode="direct_plus_ensg"
    )
    rep_k562_ensg = _map_replogle_dataset_to_vocab(
        rep_k562_raw, k562_vocab, ensg_to_hgnc, mode="direct_plus_ensg"
    )
    rep_rpe1_dir = _map_replogle_dataset_to_vocab(
        rep_rpe1_raw, rpe1_vocab, ensg_to_hgnc, mode="direct_symbol_only"
    )
    rep_k562_dir = _map_replogle_dataset_to_vocab(
        rep_k562_raw, k562_vocab, ensg_to_hgnc, mode="direct_symbol_only"
    )

    intra_rpe1_primary = _evaluate_context_vs_replogle(
        genes_ordered=genes_30,
        pred_profiles=rpe1_profs,
        rep_mapped=rep_rpe1_ensg,
        vocab_genes=rpe1_vocab,
        include_per_gene=True,
    )
    intra_k562_primary = _evaluate_context_vs_replogle(
        genes_ordered=genes_30,
        pred_profiles=k562_profs,
        rep_mapped=rep_k562_ensg,
        vocab_genes=k562_vocab,
        include_per_gene=True,
    )
    intra_rpe1_direct_sens = _evaluate_context_vs_replogle(
        genes_ordered=genes_30,
        pred_profiles=rpe1_profs,
        rep_mapped=rep_rpe1_dir,
        vocab_genes=rpe1_vocab,
        include_per_gene=False,
    )
    intra_k562_direct_sens = _evaluate_context_vs_replogle(
        genes_ordered=genes_30,
        pred_profiles=k562_profs,
        rep_mapped=rep_k562_dir,
        vocab_genes=k562_vocab,
        include_per_gene=False,
    )

    # ------------------------------------------------------------------
    # Critical Cell-Context Specificity Test (RPE1 vs K562 on shared measured vocab)
    # ------------------------------------------------------------------
    def _run_cross_context_specificity(
        rep_rpe1_m: Mapping[str, Any],
        rep_k562_m: Mapping[str, Any],
    ) -> dict[str, Any]:
        rpe1_set = set(rep_rpe1_m["aligned_genes"])
        k562_set = set(rep_k562_m["aligned_genes"])
        shared_genes = [g for g in rpe1_vocab if g in rpe1_set and g in k562_set]
        vocab_pos = {g: i for i, g in enumerate(rpe1_vocab)}
        r_aln_pos = {g: i for i, g in enumerate(rep_rpe1_m["aligned_genes"])}
        k_aln_pos = {g: i for i, g in enumerate(rep_k562_m["aligned_genes"])}

        dec_idx = np.asarray([vocab_pos[g] for g in shared_genes], dtype=np.int64)
        r_col_idx = np.asarray([r_aln_pos[g] for g in shared_genes], dtype=np.int64)
        k_col_idx = np.asarray([k_aln_pos[g] for g in shared_genes], dtype=np.int64)

        k_n = len(genes_30)
        g_s = len(shared_genes)
        pred_res = {
            "rpe1": np.stack([rpe1_profs[g]["mean_residual_delta"][dec_idx] for g in genes_30]),
            "k562": np.stack([k562_profs[g]["mean_residual_delta"][dec_idx] for g in genes_30]),
        }
        pred_lfc = {
            "rpe1": np.stack([rpe1_profs[g]["mean_predicted_lfc"][dec_idx] for g in genes_30]),
            "k562": np.stack([k562_profs[g]["mean_predicted_lfc"][dec_idx] for g in genes_30]),
        }
        real_z = {
            "rpe1": np.stack(
                [
                    rep_rpe1_m["matrix_f64"][rep_rpe1_m["pert_to_row"][g]][r_col_idx]
                    for g in genes_30
                ]
            ),
            "k562": np.stack(
                [
                    rep_k562_m["matrix_f64"][rep_k562_m["pert_to_row"][g]][k_col_idx]
                    for g in genes_30
                ]
            ),
        }

        idx_s = np.arange(g_s, dtype=np.int64)
        top150_by_real: dict[str, list[np.ndarray]] = {}
        for rc in ("rpe1", "k562"):
            top150_by_real[rc] = [
                np.lexsort((idx_s, -np.abs(real_z[rc][i])))[:150] for i in range(k_n)
            ]

        mat_2x2: dict[str, dict[str, Any]] = {}
        per_gene_sp_full: dict[tuple[str, str], np.ndarray] = {}
        per_gene_sp_150: dict[tuple[str, str], np.ndarray] = {}
        per_gene_lfc_sp_full: dict[tuple[str, str], np.ndarray] = {}
        per_gene_lfc_sp_150: dict[tuple[str, str], np.ndarray] = {}

        for pc in ("rpe1", "k562"):
            mat_2x2[f"pred_{pc}"] = {}
            for rc in ("rpe1", "k562"):
                pr_m = pred_res[pc]
                pl_m = pred_lfc[pc]
                rz_m = real_z[rc]
                pds_rc = compute_pds_matrix(pr_m, rz_m, metric="cosine")
                pds_rl = compute_pds_matrix(pr_m, rz_m, metric="l1")
                pds_lc = compute_pds_matrix(
                    pl_m - np.mean(pl_m, axis=0, keepdims=True),
                    rz_m - np.mean(rz_m, axis=0, keepdims=True),
                    metric="cosine",
                )

                sp_f = np.asarray([_safe_spearman(pr_m[i], rz_m[i]) for i in range(k_n)])
                pe_f = np.asarray([_safe_pearson(pr_m[i], rz_m[i]) for i in range(k_n)])
                sp_150 = np.asarray(
                    [
                        _safe_spearman(
                            pr_m[i, top150_by_real[rc][i]], rz_m[i, top150_by_real[rc][i]]
                        )
                        for i in range(k_n)
                    ]
                )
                pe_150 = np.asarray(
                    [
                        _safe_pearson(
                            pr_m[i, top150_by_real[rc][i]], rz_m[i, top150_by_real[rc][i]]
                        )
                        for i in range(k_n)
                    ]
                )
                lsp_f = np.asarray([_safe_spearman(pl_m[i], rz_m[i]) for i in range(k_n)])
                lsp_150 = np.asarray(
                    [
                        _safe_spearman(
                            pl_m[i, top150_by_real[rc][i]], rz_m[i, top150_by_real[rc][i]]
                        )
                        for i in range(k_n)
                    ]
                )
                des_150 = np.asarray(
                    [
                        compute_des_vs_reference(pr_m[i], rz_m[i], top_k_list=(150,))[
                            "sign_concordance_top150"
                        ]
                        for i in range(k_n)
                    ]
                )

                per_gene_sp_full[(pc, rc)] = sp_f
                per_gene_sp_150[(pc, rc)] = sp_150
                per_gene_lfc_sp_full[(pc, rc)] = lsp_f
                per_gene_lfc_sp_150[(pc, rc)] = lsp_150

                mat_2x2[f"pred_{pc}"][f"real_{rc}"] = {
                    "pds_res_cosine": _safe_float(pds_rc["mean_pds"]),
                    "pds_res_l1": _safe_float(pds_rl["mean_pds"]),
                    "pairwise_auroc_res_cosine": _safe_float(pds_rc["pairwise_auroc"]),
                    "pds_centered_lfc_cosine": _safe_float(pds_lc["mean_pds"]),
                    "res_delta_spearman_full_mean": _safe_float(np.mean(sp_f)),
                    "res_delta_spearman_full_median": _safe_float(np.median(sp_f)),
                    "res_delta_pearson_full_mean": _safe_float(np.mean(pe_f)),
                    "res_delta_spearman_top150_mean": _safe_float(np.mean(sp_150)),
                    "res_delta_spearman_top150_median": _safe_float(np.median(sp_150)),
                    "res_delta_pearson_top150_mean": _safe_float(np.mean(pe_150)),
                    "lfc_delta_spearman_full_mean": _safe_float(np.mean(lsp_f)),
                    "lfc_delta_spearman_top150_mean": _safe_float(np.mean(lsp_150)),
                    "des_res_sign_concordance_top150_mean": _safe_float(np.mean(des_150)),
                }

        specificity_tests = {
            "rpe1_pred_gt_k562_pred_on_real_rpe1_res_spearman_full": _safe_wilcoxon(
                per_gene_sp_full[("rpe1", "rpe1")],
                per_gene_sp_full[("k562", "rpe1")],
                alternative="greater",
            ),
            "rpe1_pred_gt_k562_pred_on_real_rpe1_res_spearman_top150": _safe_wilcoxon(
                per_gene_sp_150[("rpe1", "rpe1")],
                per_gene_sp_150[("k562", "rpe1")],
                alternative="greater",
            ),
            "k562_pred_gt_rpe1_pred_on_real_k562_res_spearman_full": _safe_wilcoxon(
                per_gene_sp_full[("k562", "k562")],
                per_gene_sp_full[("rpe1", "k562")],
                alternative="greater",
            ),
            "k562_pred_gt_rpe1_pred_on_real_k562_res_spearman_top150": _safe_wilcoxon(
                per_gene_sp_150[("k562", "k562")],
                per_gene_sp_150[("rpe1", "k562")],
                alternative="greater",
            ),
            "rpe1_pred_gt_k562_pred_on_real_rpe1_lfc_spearman_top150": _safe_wilcoxon(
                per_gene_lfc_sp_150[("rpe1", "rpe1")],
                per_gene_lfc_sp_150[("k562", "rpe1")],
                alternative="greater",
            ),
            "k562_pred_gt_rpe1_pred_on_real_k562_lfc_spearman_top150": _safe_wilcoxon(
                per_gene_lfc_sp_150[("k562", "k562")],
                per_gene_lfc_sp_150[("rpe1", "k562")],
                alternative="greater",
            ),
        }

        # Tissue-difference vector correlation (ZERO raw cross-decoder subtraction: row-robust-Z!).
        def _tissue_diff_block(p_rpe1_mat: np.ndarray, p_k562_mat: np.ndarray) -> dict[str, Any]:
            z_pr = row_robust_zscore_matrix(p_rpe1_mat)
            z_pk = row_robust_zscore_matrix(p_k562_mat)
            z_rr = row_robust_zscore_matrix(real_z["rpe1"])
            z_rk = row_robust_zscore_matrix(real_z["k562"])

            diff_p = z_pr - z_pk
            diff_r = z_rr - z_rk

            sp_full: list[float] = []
            pe_full: list[float] = []
            sp_top300: list[float] = []
            pe_top300: list[float] = []
            amp_p: list[float] = []
            amp_r: list[float] = []
            for i in range(k_n):
                dp_i = diff_p[i]
                dr_i = diff_r[i]
                sp_full.append(_safe_spearman(dp_i, dr_i))
                pe_full.append(_safe_pearson(dp_i, dr_i))
                top300_div = np.lexsort((idx_s, -np.abs(dr_i)))[:300]
                sp_top300.append(_safe_spearman(dp_i[top300_div], dr_i[top300_div]))
                pe_top300.append(_safe_pearson(dp_i[top300_div], dr_i[top300_div]))
                amp_p.append(float(np.linalg.norm(dp_i)))
                amp_r.append(float(np.linalg.norm(dr_i)))

            return {
                "full_shared_vocab_spearman": _summarize_scalar_stats(sp_full),
                "full_shared_vocab_pearson": _summarize_scalar_stats(pe_full),
                "top300_tissue_divergent_spearman": _summarize_scalar_stats(sp_top300),
                "top300_tissue_divergent_pearson": _summarize_scalar_stats(pe_top300),
                "wilcoxon_full_spearman_gt_zero": _safe_wilcoxon(
                    sp_full, None, alternative="greater"
                ),
                "wilcoxon_top300_spearman_gt_zero": _safe_wilcoxon(
                    sp_top300, None, alternative="greater"
                ),
                "context_shift_amplitude_corr_across_30_genes": {
                    "spearman": _safe_spearman_with_pvalue(amp_p, amp_r),
                    "pearson": _safe_pearson_with_pvalue(amp_p, amp_r),
                },
            }

        return {
            "n_shared_measured_genes": g_s,
            "matrix_2x2": mat_2x2,
            "wilcoxon_paired_specificity_tests": specificity_tests,
            "tissue_difference_row_robust_z_residual_delta": _tissue_diff_block(
                pred_res["rpe1"], pred_res["k562"]
            ),
            "tissue_difference_row_robust_z_predicted_lfc": _tissue_diff_block(
                pred_lfc["rpe1"], pred_lfc["k562"]
            ),
        }

    cross_ctx_primary = _run_cross_context_specificity(rep_rpe1_ensg, rep_k562_ensg)
    cross_ctx_direct_sens = _run_cross_context_specificity(rep_rpe1_dir, rep_k562_dir)

    # Prediction shift CellGemma(RPE1) vs CellGemma(K562) vs intra-context i != j noise floor.
    def _stage1_shift_suite(
        keys: Sequence[str],
        profs_a: Mapping[str, Mapping[str, Any]],
        profs_b: Mapping[str, Mapping[str, Any]],
        label_a: str,
        label_b: str,
    ) -> dict[str, Any]:
        metric_specs: tuple[tuple[str, str, Callable[[Any, Any], float]], ...] = (
            (
                "top50_rbo_09_norm",
                "rep_ordered_signed",
                lambda x, y: rank_biased_overlap(x, y, p=0.9, depth=50),
            ),
            (
                "top150_signed_jaccard",
                "rep_ordered_signed",
                lambda x, y: signed_jaccard(x, y, top_k=150),
            ),
            ("w_bar_cosine", "rep_weights", w_bar_cosine),
        )
        out_m: dict[str, Any] = {}
        for m_name, field, fn in metric_specs:
            cross_v: list[float] = []
            intra_a_v: list[float] = []
            intra_b_v: list[float] = []
            intra_pool_v: list[float] = []
            same_idx_v: list[float] = []
            all9_v: list[float] = []
            for k_item in keys:
                la = profs_a[k_item][field]
                lb = profs_b[k_item][field]
                comp = compute_symmetric_cross_cell_comparison(la, lb, fn)
                cross_v.append(float(comp["cross_i_neq_j_mean"]))
                intra_a_v.append(float(comp["intra_a_i_lt_j_mean"]))
                intra_b_v.append(float(comp["intra_b_i_lt_j_mean"]))
                intra_pool_v.append(float(comp["intra_pooled_i_lt_j_mean"]))
                same_idx_v.append(float(comp["same_cell_i_eq_j_diagnostic"]))
                all9_v.append(float(np.mean([fn(x, y) for x in la for y in lb])))
            out_m[m_name] = {
                "cross_i_neq_j": _summarize_scalar_stats(cross_v),
                f"intra_{label_a}_i_lt_j": _summarize_scalar_stats(intra_a_v),
                f"intra_{label_b}_i_lt_j": _summarize_scalar_stats(intra_b_v),
                "intra_pooled_i_lt_j": _summarize_scalar_stats(intra_pool_v),
                "same_cell_idx_i_eq_j_diagnostic": _summarize_scalar_stats(same_idx_v),
                "all_9_pairs_diagnostic": _summarize_scalar_stats(all9_v),
                f"wilcoxon_cross_lt_intra_{label_a}": _safe_wilcoxon(
                    cross_v, intra_a_v, alternative="less"
                ),
                f"wilcoxon_cross_lt_intra_{label_b}": _safe_wilcoxon(
                    cross_v, intra_b_v, alternative="less"
                ),
                "wilcoxon_cross_lt_intra_pooled": _safe_wilcoxon(
                    cross_v, intra_pool_v, alternative="less"
                ),
            }
        return out_m

    rpe1_vs_k562_s1_shift = _stage1_shift_suite(
        genes_30, rpe1_profs, k562_profs, "rpe1", "k562"
    )

    # ------------------------------------------------------------------
    # Secondary Stage-1-Only Drug Probe in RPE1 (10 drugs @ 0.5 uM, ZERO Stage 2!)
    # ------------------------------------------------------------------
    rpe1_drug_keys = list(GATE_B1_SECONDARY_RPE1_DRUGS)
    rpe1_drug_profs = profiles["b1_rpe1_drug_stage1_only"]
    tahoe_05_profs = profiles["c_dose_0_5_uM"]
    for dk in rpe1_drug_keys:
        if rpe1_drug_profs[dk]["mean_residual_delta"] is not None:
            raise AssertionError(
                f"Stage 2 leakage detected on Stage-1-only RPE1 drug probe {dk!r}"
            )
    s1_drug_probe_shift = _stage1_shift_suite(
        rpe1_drug_keys, rpe1_drug_profs, tahoe_05_profs, "rpe1_renorm", "tahoe_native"
    )
    per_drug_s1_probe: list[dict[str, Any]] = []
    for dk in rpe1_drug_keys:
        pa_d = rpe1_drug_profs[dk]
        pb_d = tahoe_05_profs[dk]
        rbo_c = compute_symmetric_cross_cell_comparison(
            pa_d["rep_ordered_signed"],
            pb_d["rep_ordered_signed"],
            lambda x, y: rank_biased_overlap(x, y, p=0.9, depth=50),
        )
        jac_c = compute_symmetric_cross_cell_comparison(
            pa_d["rep_ordered_signed"],
            pb_d["rep_ordered_signed"],
            lambda x, y: signed_jaccard(x, y, top_k=150),
        )
        cos_c = compute_symmetric_cross_cell_comparison(
            pa_d["rep_weights"], pb_d["rep_weights"], w_bar_cosine
        )
        per_drug_s1_probe.append(
            {
                "drug": dk,
                "drug_stratum": str(pa_d["task_meta"].get("drug_stratum") or ""),
                "rpe1_mean_n_unique_degs": _safe_float(pa_d["mean_n_unique_degs"]),
                "tahoe_mean_n_unique_degs": _safe_float(pb_d["mean_n_unique_degs"]),
                "cross_i_neq_j_top50_rbo": _safe_float(rbo_c["cross_i_neq_j_mean"]),
                "intra_tahoe_top50_rbo": _safe_float(rbo_c["intra_b_i_lt_j_mean"]),
                "intra_rpe1_top50_rbo": _safe_float(rbo_c["intra_a_i_lt_j_mean"]),
                "cross_i_neq_j_top150_jaccard": _safe_float(jac_c["cross_i_neq_j_mean"]),
                "cross_i_neq_j_w_bar_cosine": _safe_float(cos_c["cross_i_neq_j_mean"]),
                "intra_tahoe_w_bar_cosine": _safe_float(cos_c["intra_b_i_lt_j_mean"]),
                "intra_rpe1_w_bar_cosine": _safe_float(cos_c["intra_a_i_lt_j_mean"]),
                "consensus_w_bar_cosine": _safe_float(w_bar_cosine(pa_d["w_bar"], pb_d["w_bar"])),
            }
        )

    return {
        "gate": "gate_b1_non_tumor_rpe1_vs_k562",
        "domain_status": "in_distribution",
        "scientific_scope_note": (
            "Replogle et al. 2022 RPE1 and K562 bulk CRISPRi perturbations are part of "
            "google/cellgemma-e4b's fine-tuning corpus. Gate B1 therefore evaluates "
            "in-distribution non-tumor transcriptional fidelity and genuine conditioning on "
            "'Source:' (NOT zero-shot out-of-distribution gene generalization)."
        ),
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "replogle_mapping_audits": {
            "primary_direct_plus_ensg": {
                "rpe1": rep_rpe1_ensg["mapping_audit"],
                "k562": rep_k562_ensg["mapping_audit"],
            },
            "sensitivity_direct_symbol_only": {
                "rpe1": rep_rpe1_dir["mapping_audit"],
                "k562": rep_k562_dir["mapping_audit"],
            },
        },
        "intra_context_primary_direct_plus_ensg": {
            "rpe1": intra_rpe1_primary,
            "k562": intra_k562_primary,
        },
        "intra_context_sensitivity_direct_symbol_only": {
            "rpe1": intra_rpe1_direct_sens,
            "k562": intra_k562_direct_sens,
        },
        "cell_context_specificity_primary_direct_plus_ensg": cross_ctx_primary,
        "cell_context_specificity_sensitivity_direct_symbol_only": cross_ctx_direct_sens,
        "prediction_shift_rpe1_vs_k562_stage1": rpe1_vs_k562_s1_shift,
        "secondary_rpe1_drug_stage1_only_probe": {
            "n_drugs": len(rpe1_drug_keys),
            "stage2_decoded": False,
            "note": (
                "Evaluates Stage 1 signed token shift between rpe1_renorm (1,543 UMIs) and "
                "tahoe_native (1,543 UMIs) at 0.5 uM using symmetric i != j pairing; ZERO "
                "decoders/tahoe Stage 2 decoding is applied to rpe1_renorm."
            ),
            "symmetric_i_neq_j_vs_intra_noise": s1_drug_probe_shift,
            "per_drug_audit": per_drug_s1_probe,
        },
    }


def _analyze_gate_b2_modality(
    *,
    gate_label: str,
    pair_specs: Sequence[tuple[str, str, str, bool]],
    fwd_profiles: Mapping[str, Mapping[str, Any]],
    rev_profiles: Mapping[str, Mapping[str, Any]],
    single_profiles: Mapping[str, Mapping[str, Any]],
    gene_vocab: Sequence[str],
    key_transform: Callable[[str], str],
) -> dict[str, Any]:
    """Evaluate Gate B2a (Dual-CRISPRi) or Gate B2b (Dual-Drug) independently."""
    t0 = time.perf_counter()
    vocab_to_idx = {str(g).upper(): i for i, g in enumerate(gene_vocab)}

    def _combine_w_bar(
        w_a: Mapping[str, float], w_b: Mapping[str, float], scale: float
    ) -> dict[str, float]:
        keys = set(w_a.keys()) | set(w_b.keys())
        out: dict[str, float] = {}
        for g in keys:
            val = scale * (float(w_a.get(g, 0.0)) + float(w_b.get(g, 0.0)))
            if val != 0.0:
                out[g] = val
        return out

    def _eval_vec_vs_null(vec_ab: np.ndarray, vec_null: np.ndarray) -> dict[str, float]:
        diff = vec_ab - vec_null
        ss_res = float(np.dot(diff, diff))
        ab_c = vec_ab - float(np.mean(vec_ab))
        ss_tot_c = float(np.dot(ab_c, ab_c))
        ss_tot_u = float(np.dot(vec_ab, vec_ab))
        return {
            "cosine": _safe_cosine(vec_ab, vec_null),
            "spearman": _safe_spearman(vec_ab, vec_null),
            "pearson": _safe_pearson(vec_ab, vec_null),
            "r2_centered": float(1.0 - ss_res / ss_tot_c) if ss_tot_c > 0.0 else 0.0,
            "r2_uncentered": float(1.0 - ss_res / ss_tot_u) if ss_tot_u > 0.0 else 0.0,
        }

    def _eval_s1_vs_null(
        w_ab: Mapping[str, float],
        tok_ab: Sequence[str],
        w_null: Mapping[str, float],
    ) -> dict[str, float]:
        tok_null = consensus_to_ranked_signed_tokens(w_null)
        return {
            "top50_rbo_09_norm": rank_biased_overlap(tok_ab, tok_null, p=0.9, depth=50),
            "top150_signed_jaccard": signed_jaccard(tok_ab, tok_null, top_k=150),
            "w_bar_cosine": w_bar_cosine(w_ab, w_null),
        }

    per_pair_records: list[dict[str, Any]] = []
    order_inv_records: list[dict[str, Any]] = []
    res_ols_by_pair: list[list[np.ndarray]] = []

    for raw_a, raw_b, category, test_reverse in pair_specs:
        ka = key_transform(raw_a)
        kb = key_transform(raw_b)
        pair_id = f"{ka}__{kb}"
        p_ab = fwd_profiles[pair_id]
        p_a = single_profiles[ka]
        p_b = single_profiles[kb]

        res_a = p_a["mean_residual_delta"]
        res_b = p_b["mean_residual_delta"]
        res_ab = p_ab["mean_residual_delta"]
        lfc_a = p_a["mean_predicted_lfc"]
        lfc_b = p_b["mean_predicted_lfc"]
        lfc_ab = p_ab["mean_predicted_lfc"]
        base_lfc = p_ab["mean_baseline_lfc"]

        # 1. Linear null comparisons (consensus AB vs additive, average, A alone, B alone).
        linear_nulls = {
            "residual_delta": {
                "additive": _eval_vec_vs_null(res_ab, res_a + res_b),
                "average": _eval_vec_vs_null(res_ab, 0.5 * (res_a + res_b)),
                "a_alone": _eval_vec_vs_null(res_ab, res_a),
                "b_alone": _eval_vec_vs_null(res_ab, res_b),
            },
            "predicted_lfc": {
                "additive": _eval_vec_vs_null(lfc_ab, lfc_a + lfc_b),
                "additive_single_baseline": _eval_vec_vs_null(lfc_ab, lfc_a + lfc_b - base_lfc),
                "average": _eval_vec_vs_null(lfc_ab, 0.5 * (lfc_a + lfc_b)),
                "a_alone": _eval_vec_vs_null(lfc_ab, lfc_a),
                "b_alone": _eval_vec_vs_null(lfc_ab, lfc_b),
            },
            "stage1": {
                "additive": _eval_s1_vs_null(
                    p_ab["w_bar"],
                    p_ab["ranked_signed"],
                    _combine_w_bar(p_a["w_bar"], p_b["w_bar"], 1.0),
                ),
                "average": _eval_s1_vs_null(
                    p_ab["w_bar"],
                    p_ab["ranked_signed"],
                    _combine_w_bar(p_a["w_bar"], p_b["w_bar"], 0.5),
                ),
                "a_alone": _eval_s1_vs_null(p_ab["w_bar"], p_ab["ranked_signed"], p_a["w_bar"]),
                "b_alone": _eval_s1_vs_null(p_ab["w_bar"], p_ab["ranked_signed"], p_b["w_bar"]),
            },
        }

        # 2. Dual-component retention (A-specific and B-specific top-50 DEGs).
        retention = compute_dual_component_retention(
            res_a, res_b, res_ab, p_ab["w_bar"], gene_vocab, top_k=50
        )

        # 3. Reproducible non-additive signal across disjoint repeats/cells (i != j) + OLS control.
        active_genes: set[str] = set()
        for prof_x in (p_a, p_b, p_ab):
            for rw in prof_x["rep_weights"]:
                active_genes.update(rw.keys())
        active_idx = np.asarray(
            sorted(vocab_to_idx[g] for g in active_genes if g in vocab_to_idx), dtype=np.int64
        )

        def _nonadditive_for_space(
            rep_a_mat: np.ndarray,
            rep_b_mat: np.ndarray,
            rep_ab_mat: np.ndarray,
            act_idx: np.ndarray = active_idx,
        ) -> dict[str, Any]:
            n_r = int(rep_ab_mat.shape[0])
            fits = [
                compute_linear_and_ols_residuals(rep_a_mat[r], rep_b_mat[r], rep_ab_mat[r])
                for r in range(n_r)
            ]
            out_s: dict[str, Any] = {
                "ols_alpha_mean": _safe_float(np.mean([f["alpha"] for f in fits])),
                "ols_beta_mean": _safe_float(np.mean([f["beta"] for f in fits])),
                "ols_alpha_plus_beta_mean": _safe_float(
                    np.mean([f["alpha_plus_beta"] for f in fits])
                ),
                "ols_r2_uncentered_mean": _safe_float(
                    np.mean([f["r2_ols_uncentered"] for f in fits])
                ),
                "ols_r2_centered_mean": _safe_float(
                    np.mean([f["r2_ols_centered"] for f in fits])
                ),
                "ols_residual_norm_ratio_mean": _safe_float(
                    np.mean([f["ols_residual_norm_ratio"] for f in fits])
                ),
                "n_active_union_degs": int(act_idx.size),
            }
            for res_key in ("res_add", "res_avg", "res_ols"):
                sp_full_pairs: list[float] = []
                pe_full_pairs: list[float] = []
                sp_act_pairs: list[float] = []
                pe_act_pairs: list[float] = []
                for i in range(n_r):
                    for j in range(i + 1, n_r):
                        vi = fits[i][res_key]
                        vj = fits[j][res_key]
                        sp_full_pairs.append(_safe_spearman(vi, vj))
                        pe_full_pairs.append(_safe_pearson(vi, vj))
                        if act_idx.size >= 2:
                            sp_act_pairs.append(_safe_spearman(vi[act_idx], vj[act_idx]))
                            pe_act_pairs.append(_safe_pearson(vi[act_idx], vj[act_idx]))
                        else:
                            sp_act_pairs.append(0.0)
                            pe_act_pairs.append(0.0)
                out_s[res_key] = {
                    "full_vocab_spearman_mean": _safe_float(np.mean(sp_full_pairs)),
                    "full_vocab_spearman_median": _safe_float(np.median(sp_full_pairs)),
                    "full_vocab_pearson_mean": _safe_float(np.mean(pe_full_pairs)),
                    "full_vocab_pearson_median": _safe_float(np.median(pe_full_pairs)),
                    "active_union_degs_spearman_mean": _safe_float(np.mean(sp_act_pairs)),
                    "active_union_degs_spearman_median": _safe_float(np.median(sp_act_pairs)),
                    "active_union_degs_pearson_mean": _safe_float(np.mean(pe_act_pairs)),
                    "active_union_degs_pearson_median": _safe_float(np.median(pe_act_pairs)),
                }
            return out_s

        nonadditive = {
            "residual_delta": _nonadditive_for_space(
                p_a["rep_residual_deltas"],
                p_b["rep_residual_deltas"],
                p_ab["rep_residual_deltas"],
            ),
            "predicted_lfc": _nonadditive_for_space(
                p_a["rep_predicted_lfcs"],
                p_b["rep_predicted_lfcs"],
                p_ab["rep_predicted_lfcs"],
            ),
        }

        res_ols_by_pair.append(
            [
                compute_linear_and_ols_residuals(
                    p_a["rep_residual_deltas"][r],
                    p_b["rep_residual_deltas"][r],
                    p_ab["rep_residual_deltas"][r],
                )["res_ols"]
                for r in range(int(p_ab["rep_residual_deltas"].shape[0]))
            ]
        )
        cons_ols_fit = compute_linear_and_ols_residuals(res_a, res_b, res_ab)

        pair_rec: dict[str, Any] = {
            "pair_id": pair_id,
            "component_a": ka,
            "component_b": kb,
            "pair_category": category,
            "test_reverse": bool(test_reverse),
            "linear_nulls": linear_nulls,
            "dual_component_retention": retention,
            "nonadditive_disjoint_i_neq_j": nonadditive,
            "consensus_ols_fit_residual_delta": {
                "alpha": _safe_float(cons_ols_fit["alpha"]),
                "beta": _safe_float(cons_ols_fit["beta"]),
                "alpha_plus_beta": _safe_float(cons_ols_fit["alpha_plus_beta"]),
                "r2_uncentered": _safe_float(cons_ols_fit["r2_ols_uncentered"]),
                "r2_centered": _safe_float(cons_ols_fit["r2_ols_centered"]),
                "ols_residual_norm_ratio": _safe_float(cons_ols_fit["ols_residual_norm_ratio"]),
            },
        }

        # 4. Order invariance (AB vs BA) with Adjustment #1 i != j symmetry & bias test.
        if test_reverse and pair_id in rev_profiles:
            p_ba = rev_profiles[pair_id]
            oi_metrics: dict[str, Any] = {
                "top50_rbo_09_norm": compute_symmetric_cross_cell_comparison(
                    p_ab["rep_ordered_signed"],
                    p_ba["rep_ordered_signed"],
                    lambda x, y: rank_biased_overlap(x, y, p=0.9, depth=50),
                ),
                "top150_signed_jaccard": compute_symmetric_cross_cell_comparison(
                    p_ab["rep_ordered_signed"],
                    p_ba["rep_ordered_signed"],
                    lambda x, y: signed_jaccard(x, y, top_k=150),
                ),
                "w_bar_cosine": compute_symmetric_cross_cell_comparison(
                    p_ab["rep_weights"], p_ba["rep_weights"], w_bar_cosine
                ),
                "residual_delta_spearman": compute_symmetric_cross_cell_comparison(
                    list(p_ab["rep_residual_deltas"]),
                    list(p_ba["rep_residual_deltas"]),
                    _safe_spearman,
                ),
                "residual_delta_cosine": compute_symmetric_cross_cell_comparison(
                    list(p_ab["rep_residual_deltas"]),
                    list(p_ba["rep_residual_deltas"]),
                    _safe_cosine,
                ),
                "predicted_lfc_cosine": compute_symmetric_cross_cell_comparison(
                    list(p_ab["rep_predicted_lfcs"]),
                    list(p_ba["rep_predicted_lfcs"]),
                    _safe_cosine,
                ),
                "predicted_lfc_spearman": compute_symmetric_cross_cell_comparison(
                    list(p_ab["rep_predicted_lfcs"]),
                    list(p_ba["rep_predicted_lfcs"]),
                    _safe_spearman,
                ),
            }
            for m_d in oi_metrics.values():
                ceil_v = float(m_d["intra_pooled_i_lt_j_mean"])
                m_d["retention_vs_intra_ceiling"] = (
                    float(m_d["cross_i_neq_j_mean"] / ceil_v) if ceil_v > 1e-12 else 0.0
                )

            # Positional bias test: does position 1 systematically dominate position 2?
            res_ba = p_ba["mean_residual_delta"]
            pb_fwd_cos = _safe_cosine(res_ab, res_a) - _safe_cosine(res_ab, res_b)
            pb_rev_cos = _safe_cosine(res_ba, res_b) - _safe_cosine(res_ba, res_a)
            pb_fwd_sp = _safe_spearman(res_ab, res_a) - _safe_spearman(res_ab, res_b)
            pb_rev_sp = _safe_spearman(res_ba, res_b) - _safe_spearman(res_ba, res_a)
            pb_fwd_w = w_bar_cosine(p_ab["w_bar"], p_a["w_bar"]) - w_bar_cosine(
                p_ab["w_bar"], p_b["w_bar"]
            )
            pb_rev_w = w_bar_cosine(p_ba["w_bar"], p_b["w_bar"]) - w_bar_cosine(
                p_ba["w_bar"], p_a["w_bar"]
            )
            pos_bias = {
                "residual_delta_cosine": {
                    "fwd_sim_ab_a_minus_b": _safe_float(pb_fwd_cos),
                    "rev_sim_ba_b_minus_a": _safe_float(pb_rev_cos),
                    "mean_pos1_minus_pos2": _safe_float(0.5 * (pb_fwd_cos + pb_rev_cos)),
                },
                "residual_delta_spearman": {
                    "fwd_sim_ab_a_minus_b": _safe_float(pb_fwd_sp),
                    "rev_sim_ba_b_minus_a": _safe_float(pb_rev_sp),
                    "mean_pos1_minus_pos2": _safe_float(0.5 * (pb_fwd_sp + pb_rev_sp)),
                },
                "stage1_w_bar_cosine": {
                    "fwd_sim_ab_a_minus_b": _safe_float(pb_fwd_w),
                    "rev_sim_ba_b_minus_a": _safe_float(pb_rev_w),
                    "mean_pos1_minus_pos2": _safe_float(0.5 * (pb_fwd_w + pb_rev_w)),
                },
            }
            oi_rec = {
                "pair_id": pair_id,
                "pair_category": category,
                "metrics": oi_metrics,
                "positional_bias": pos_bias,
            }
            order_inv_records.append(oi_rec)
            pair_rec["order_invariance"] = oi_rec

        per_pair_records.append(pair_rec)

    # Aggregate summaries across all forward pairs AND per pair_category.
    def _aggregate_subset(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        ln_agg: dict[str, dict[str, dict[str, Any]]] = {}
        for space in ("residual_delta", "predicted_lfc", "stage1"):
            ln_agg[space] = {}
            null_keys = list(recs[0]["linear_nulls"][space].keys())
            for nk in null_keys:
                m_keys = list(recs[0]["linear_nulls"][space][nk].keys())
                ln_agg[space][nk] = {
                    mk: _summarize_scalar_stats(
                        [r["linear_nulls"][space][nk][mk] for r in recs]
                    )
                    for mk in m_keys
                }

        ret_keys = (
            "retention_a_sign_match",
            "retention_b_sign_match",
            "min_retention_sign_match",
            "dominance_ratio_sign_match",
            "retention_a_sign_only",
            "retention_b_sign_only",
            "min_retention_sign_only",
            "retention_a_stage1_support",
            "retention_b_stage1_support",
            "min_retention_stage1_support",
            "dominance_ratio_stage1_support",
        )
        ret_agg = {
            rk: _summarize_scalar_stats([r["dual_component_retention"][rk] for r in recs])
            for rk in ret_keys
        }
        min_sm = np.asarray(
            [r["dual_component_retention"]["min_retention_sign_match"] for r in recs],
            dtype=np.float64,
        )
        ret_agg["frac_pairs_min_retention_ge_030"] = _safe_float(np.mean(min_sm >= 0.30))
        ret_agg["frac_pairs_min_retention_ge_050"] = _safe_float(np.mean(min_sm >= 0.50))

        na_agg: dict[str, Any] = {}
        for space in ("residual_delta", "predicted_lfc"):
            sp_block: dict[str, Any] = {
                "ols_alpha": _summarize_scalar_stats(
                    [r["nonadditive_disjoint_i_neq_j"][space]["ols_alpha_mean"] for r in recs]
                ),
                "ols_beta": _summarize_scalar_stats(
                    [r["nonadditive_disjoint_i_neq_j"][space]["ols_beta_mean"] for r in recs]
                ),
                "ols_alpha_plus_beta": _summarize_scalar_stats(
                    [
                        r["nonadditive_disjoint_i_neq_j"][space]["ols_alpha_plus_beta_mean"]
                        for r in recs
                    ]
                ),
                "ols_r2_uncentered": _summarize_scalar_stats(
                    [
                        r["nonadditive_disjoint_i_neq_j"][space]["ols_r2_uncentered_mean"]
                        for r in recs
                    ]
                ),
                "ols_r2_centered": _summarize_scalar_stats(
                    [
                        r["nonadditive_disjoint_i_neq_j"][space]["ols_r2_centered_mean"]
                        for r in recs
                    ]
                ),
                "ols_residual_norm_ratio": _summarize_scalar_stats(
                    [
                        r["nonadditive_disjoint_i_neq_j"][space]["ols_residual_norm_ratio_mean"]
                        for r in recs
                    ]
                ),
            }
            for rk in ("res_add", "res_avg", "res_ols"):
                full_sp = [
                    r["nonadditive_disjoint_i_neq_j"][space][rk]["full_vocab_spearman_median"]
                    for r in recs
                ]
                full_pe = [
                    r["nonadditive_disjoint_i_neq_j"][space][rk]["full_vocab_pearson_median"]
                    for r in recs
                ]
                act_sp = [
                    r["nonadditive_disjoint_i_neq_j"][space][rk][
                        "active_union_degs_spearman_median"
                    ]
                    for r in recs
                ]
                act_pe = [
                    r["nonadditive_disjoint_i_neq_j"][space][rk][
                        "active_union_degs_pearson_median"
                    ]
                    for r in recs
                ]
                sp_block[rk] = {
                    "full_vocab_spearman_per_pair_median": _summarize_scalar_stats(full_sp),
                    "full_vocab_pearson_per_pair_median": _summarize_scalar_stats(full_pe),
                    "active_union_degs_spearman_per_pair_median": _summarize_scalar_stats(act_sp),
                    "active_union_degs_pearson_per_pair_median": _summarize_scalar_stats(act_pe),
                    "wilcoxon_full_spearman_gt_zero": _safe_wilcoxon(
                        full_sp, None, alternative="greater"
                    ),
                    "wilcoxon_active_union_spearman_gt_zero": _safe_wilcoxon(
                        act_sp, None, alternative="greater"
                    ),
                }
            na_agg[space] = sp_block

        return {
            "n_pairs": len(recs),
            "linear_null_comparison": ln_agg,
            "dual_component_retention": ret_agg,
            "nonadditive_reproducibility_disjoint_i_neq_j": na_agg,
        }

    overall_agg = _aggregate_subset(per_pair_records)
    categories = sorted({str(r["pair_category"]) for r in per_pair_records})
    by_category = {
        cat: _aggregate_subset([r for r in per_pair_records if r["pair_category"] == cat])
        for cat in categories
    }

    # Aggregate order invariance across reverse-tested pairs.
    oi_summary: dict[str, Any] = {"n_reverse_tested_pairs": len(order_inv_records)}
    if order_inv_records:
        oi_metric_names = list(order_inv_records[0]["metrics"].keys())
        oi_metrics_agg: dict[str, Any] = {}
        for mn in oi_metric_names:
            cross_v = [r["metrics"][mn]["cross_i_neq_j_mean"] for r in order_inv_records]
            intra_p = [r["metrics"][mn]["intra_pooled_i_lt_j_mean"] for r in order_inv_records]
            same_c = [r["metrics"][mn]["same_cell_i_eq_j_diagnostic"] for r in order_inv_records]
            ret_c = [r["metrics"][mn]["retention_vs_intra_ceiling"] for r in order_inv_records]
            oi_metrics_agg[mn] = {
                "cross_i_neq_j": _summarize_scalar_stats(cross_v),
                "intra_order_ceiling_i_lt_j": _summarize_scalar_stats(intra_p),
                "retention_vs_ceiling": _summarize_scalar_stats(ret_c),
                "same_cell_i_eq_j_diagnostic": _summarize_scalar_stats(same_c),
                "wilcoxon_cross_lt_ceiling": _safe_wilcoxon(
                    cross_v, intra_p, alternative="less"
                ),
            }
        pos_bias_agg: dict[str, Any] = {}
        for pb_key in ("residual_delta_cosine", "residual_delta_spearman", "stage1_w_bar_cosine"):
            vals = [
                r["positional_bias"][pb_key]["mean_pos1_minus_pos2"] for r in order_inv_records
            ]
            pos_bias_agg[pb_key] = {
                "mean_pos1_minus_pos2_summary": _summarize_scalar_stats(vals),
                "wilcoxon_two_sided_vs_zero": _safe_wilcoxon(
                    vals, None, alternative="two-sided"
                ),
            }
        oi_summary["metrics"] = oi_metrics_agg
        oi_summary["positional_bias"] = pos_bias_agg

    # Pair-specificity audit of OLS residuals (rules out any shared generic 2-pert prompt artifact).
    n_p = len(res_ols_by_pair)
    ols_pair_spec: dict[str, Any] = {"n_pairs": n_p}
    if n_p >= 2 and len(res_ols_by_pair[0]) >= 2:
        n_rep = len(res_ols_by_pair[0])
        within_cos_p: list[float] = []
        cross_cos_p: list[float] = []
        within_sp_p: list[float] = []
        cross_sp_p: list[float] = []
        for p_i in range(n_p):
            w_c = [
                _safe_cosine(res_ols_by_pair[p_i][r1], res_ols_by_pair[p_i][r2])
                for r1 in range(n_rep)
                for r2 in range(r1 + 1, n_rep)
            ]
            w_s = [
                _safe_spearman(res_ols_by_pair[p_i][r1], res_ols_by_pair[p_i][r2])
                for r1 in range(n_rep)
                for r2 in range(r1 + 1, n_rep)
            ]
            c_c = [
                _safe_cosine(res_ols_by_pair[p_i][r1], res_ols_by_pair[q_i][r2])
                for q_i in range(n_p)
                if q_i != p_i
                for r1 in range(n_rep)
                for r2 in range(n_rep)
                if r1 != r2
            ]
            c_s = [
                _safe_spearman(res_ols_by_pair[p_i][r1], res_ols_by_pair[q_i][r2])
                for q_i in range(n_p)
                if q_i != p_i
                for r1 in range(n_rep)
                for r2 in range(n_rep)
                if r1 != r2
            ]
            within_cos_p.append(float(np.median(w_c)))
            cross_cos_p.append(float(np.median(c_c)))
            within_sp_p.append(float(np.median(w_s)))
            cross_sp_p.append(float(np.median(c_s)))

        cross_rep_pds: list[float] = []
        for r1 in range(n_rep):
            for r2 in range(r1 + 1, n_rep):
                m1 = np.stack([res_ols_by_pair[p_i][r1] for p_i in range(n_p)], axis=0)
                m2 = np.stack([res_ols_by_pair[p_i][r2] for p_i in range(n_p)], axis=0)
                cross_rep_pds.append(float(compute_pds_matrix(m1, m2, metric="cosine")["mean_pds"]))

        mean_per_pair = [np.mean(res_ols_by_pair[p_i], axis=0) for p_i in range(n_p)]
        shared_norm = float(np.linalg.norm(np.mean(mean_per_pair, axis=0)))
        mean_pair_norm = float(np.mean([float(np.linalg.norm(v)) for v in mean_per_pair]))
        ols_pair_spec.update(
            {
                "within_pair_i_neq_j_cosine": _summarize_scalar_stats(within_cos_p),
                "cross_pair_i_neq_j_cosine": _summarize_scalar_stats(cross_cos_p),
                "within_pair_i_neq_j_spearman": _summarize_scalar_stats(within_sp_p),
                "cross_pair_i_neq_j_spearman": _summarize_scalar_stats(cross_sp_p),
                "wilcoxon_within_gt_cross_cosine": _safe_wilcoxon(
                    within_cos_p, cross_cos_p, alternative="greater"
                ),
                "wilcoxon_within_gt_cross_spearman": _safe_wilcoxon(
                    within_sp_p, cross_sp_p, alternative="greater"
                ),
                "cross_repeat_res_ols_pds_cosine_mean": _safe_float(np.mean(cross_rep_pds)),
                "shared_mean_ols_norm_over_mean_pair_norm": (
                    _safe_float(shared_norm / mean_pair_norm) if mean_pair_norm > 0.0 else 0.0
                ),
            }
        )

    return {
        "gate": gate_label,
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "n_forward_pairs": len(per_pair_records),
        "n_reverse_pairs": len(order_inv_records),
        "overall": overall_agg,
        "res_ols_pair_specificity_audit": ols_pair_spec,
        "order_invariance": oi_summary,
        "by_pair_category": by_category,
        "per_pair_audit": per_pair_records,
    }


def _analyze_gate_c(
    *,
    profiles: Mapping[str, Mapping[str, Mapping[str, Any]]],
    vocabs: Mapping[str, Sequence[str]],
    v2_cache: Path,
    indices_root: Path,
    offline: bool,
) -> dict[str, Any]:
    """Run Gate C (GPU Dose-Response 0.05 -> 0.5 -> 5.0 uM vs Tahoe-100M E3 + Format + Szalai)."""
    t0 = time.perf_counter()
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_v2_gates_cpu as v2cpu

    from phenocel.index.store import ContextIndex

    p005 = profiles["c_dose_0_05_uM"]
    p05 = profiles["c_dose_0_5_uM"]
    p5 = profiles["c_dose_5_0_uM"]
    pfmt = profiles["c_format_control_5_0_uM"]
    dose_profs: dict[float, Mapping[str, Mapping[str, Any]]] = {0.05: p005, 0.5: p05, 5.0: p5}

    # Ordered global 40-drug list + all strata & sub-splits.
    strata_map: dict[str, list[str]] = {
        "global": [d for tup in GATE_C_DRUG_STRATA.values() for d in tup],
        "intracellular_oncology": list(GATE_C_DRUG_STRATA["intracellular_oncology"]),
        "neuro_cardiovascular": list(GATE_C_DRUG_STRATA["neuro_cardiovascular"]),
        "anti_infective_other": list(GATE_C_DRUG_STRATA["anti_infective_other"]),
        "anti_infective": list(GATE_C_ANTI_INFECTIVE_SUBSTRATA["anti_infective"]),
        "other_metabolic_immune": list(GATE_C_ANTI_INFECTIVE_SUBSTRATA["other_metabolic_immune"]),
    }
    drugs_40 = strata_map["global"]

    # 1. Stream experimental Tahoe-100M cell_eval plates offline via run_v2_gates_cpu.
    meta_paths = v2cpu.ensure_tahoe_metadata_cache(v2_cache, offline=offline)
    plate_paths, _dmso_path = v2cpu.ensure_tahoe_cell_eval_cache(v2_cache, offline=offline)
    cell_line_map = v2cpu.load_tahoe_cell_line_map(meta_paths["cell_line_metadata"])
    tahoe_agg = v2cpu.aggregate_tahoe_cell_eval_plates(plate_paths, cell_line_map)
    tahoe_per_dose = tahoe_agg["per_dose"]
    tahoe_2k_genes = tuple(tahoe_agg["gene_vocab"])

    # Resolve panel_key -> tahoe_drug_name from manifest task metadata.
    panel_to_tahoe_name: dict[str, str] = {}
    for dk in drugs_40:
        tn = str(p05[dk]["task_meta"]["tahoe_drug_name"])
        panel_to_tahoe_name[dk] = tn

    # Exact HVG intersection between Tahoe cell_eval (2,000) and decoders/tahoe (19,720).
    tahoe_19k_pos = {str(g).upper(): i for i, g in enumerate(vocabs["tahoe"])}
    hvg_shared_genes: list[str] = []
    hvg_tahoe_2k_cols: list[int] = []
    hvg_dec_19k_cols: list[int] = []
    for j2k, g in enumerate(tahoe_2k_genes):
        d_col = tahoe_19k_pos.get(g)
        if d_col is not None:
            hvg_shared_genes.append(g)
            hvg_tahoe_2k_cols.append(j2k)
            hvg_dec_19k_cols.append(d_col)
    hvg_2k_idx = np.asarray(hvg_tahoe_2k_cols, dtype=np.int64)
    hvg_19k_idx = np.asarray(hvg_dec_19k_cols, dtype=np.int64)

    # Extract per-drug scalar metrics for CellGemma & experimental Tahoe-100M.
    cg_scalars: dict[str, dict[float, dict[str, float]]] = {
        "l2_norm_residual_delta": {d: {} for d in GATE_C_DOSES_UM},
        "mean_per_repeat_l2_residual_delta": {d: {} for d in GATE_C_DOSES_UM},
        "l2_norm_predicted_lfc": {d: {} for d in GATE_C_DOSES_UM},
        "stage1_mean_n_unique_degs": {d: {} for d in GATE_C_DOSES_UM},
        "stage1_w_bar_l2_norm": {d: {} for d in GATE_C_DOSES_UM},
    }
    real_tahoe_l2: dict[float, dict[str, float]] = {d: {} for d in GATE_C_DOSES_UM}

    for d in GATE_C_DOSES_UM:
        cat = tahoe_per_dose[d]
        cat_pos = {nm: i for i, nm in enumerate(cat.drugs)}
        for dk in drugs_40:
            prof = dose_profs[d][dk]
            cg_scalars["l2_norm_residual_delta"][d][dk] = float(
                np.linalg.norm(prof["mean_residual_delta"])
            )
            cg_scalars["mean_per_repeat_l2_residual_delta"][d][dk] = float(
                np.mean(np.linalg.norm(prof["rep_residual_deltas"], axis=1))
            )
            cg_scalars["l2_norm_predicted_lfc"][d][dk] = float(
                np.linalg.norm(prof["mean_predicted_lfc"])
            )
            cg_scalars["stage1_mean_n_unique_degs"][d][dk] = float(prof["mean_n_unique_degs"])
            cg_scalars["stage1_w_bar_l2_norm"][d][dk] = float(prof["w_bar_l2_norm"])

            tn = panel_to_tahoe_name[dk]
            if tn not in cat_pos:
                raise KeyError(f"Tahoe drug {tn!r} ({dk}) missing from cell_eval dose {d} uM")
            row_vec = np.asarray(cat.lfc_f16[cat_pos[tn]], dtype=np.float64)
            real_tahoe_l2[d][dk] = float(np.linalg.norm(row_vec))

    # 2. Amplitude monotonicity (global + 3 strata + sub-split) side-by-side with experimental E3.
    amplitude_monotonicity: dict[str, Any] = {}
    for st_name, st_drugs in strata_map.items():
        st_block: dict[str, Any] = {"n_drugs": len(st_drugs)}
        for m_name, d_map in cg_scalars.items():
            st_block[m_name] = compute_dose_monotonicity_summary(
                [d_map[0.05][dk] for dk in st_drugs],
                [d_map[0.5][dk] for dk in st_drugs],
                [d_map[5.0][dk] for dk in st_drugs],
            )
        st_block["experimental_tahoe_e3_l2_norm"] = compute_dose_monotonicity_summary(
            [real_tahoe_l2[0.05][dk] for dk in st_drugs],
            [real_tahoe_l2[0.5][dk] for dk in st_drugs],
            [real_tahoe_l2[5.0][dk] for dk in st_drugs],
        )
        amplitude_monotonicity[st_name] = st_block

    # 3. Critical "Dose-Blindness" Test (Adjustment #1 STRICT i != j symmetry!).
    dist_specs: tuple[tuple[str, str, Callable[[Any, Any], float]], ...] = (
        ("one_minus_cos_residual_delta", "rep_residual_deltas", _safe_cosine_distance),
        ("l2_residual_delta", "rep_residual_deltas", lambda x, y: float(np.linalg.norm(x - y))),
        (
            "one_minus_top50_rbo_09_norm",
            "rep_ordered_signed",
            lambda x, y: 1.0 - rank_biased_overlap(x, y, p=0.9, depth=50),
        ),
        (
            "one_minus_top150_signed_jaccard",
            "rep_ordered_signed",
            lambda x, y: 1.0 - signed_jaccard(x, y, top_k=150),
        ),
    )

    dose_pairs: tuple[tuple[str, float, float], ...] = (
        ("0.05_vs_5.0", 0.05, 5.0),
        ("0.05_vs_0.5", 0.05, 0.5),
        ("0.5_vs_5.0", 0.5, 5.0),
    )

    def _intra_dist(items: Sequence[Any], fn: Callable[[Any, Any], float]) -> float:
        n_it = len(items)
        return float(
            np.mean([fn(items[i], items[j]) for i in range(n_it) for j in range(i + 1, n_it)])
        )

    # Precompute per-drug inter-dose and intra-dose distances across all 4 metrics.
    intra_by_metric_dose: dict[str, dict[float, dict[str, float]]] = {
        mn: {d: {} for d in GATE_C_DOSES_UM} for mn, _, _ in dist_specs
    }
    inter_by_metric_pair: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        mn: {pl: {} for pl, _, _ in dose_pairs} for mn, _, _ in dist_specs
    }

    for mn, field, fn in dist_specs:
        for dk in drugs_40:
            for d in GATE_C_DOSES_UM:
                items_d = list(dose_profs[d][dk][field])
                intra_by_metric_dose[mn][d][dk] = _intra_dist(items_d, fn)
            for pl, d_a, d_b in dose_pairs:
                comp = compute_symmetric_cross_cell_comparison(
                    list(dose_profs[d_a][dk][field]),
                    list(dose_profs[d_b][dk][field]),
                    fn,
                )
                inter_by_metric_pair[mn][pl][dk] = {
                    "cross_i_neq_j": float(comp["cross_i_neq_j_mean"]),
                    "same_cell_i_eq_j_diagnostic": float(comp["same_cell_i_eq_j_diagnostic"]),
                }

    dose_blindness_by_stratum: dict[str, Any] = {}
    for st_name, st_drugs in strata_map.items():
        st_db: dict[str, Any] = {"n_drugs": len(st_drugs)}
        for mn, _, _ in dist_specs:
            intra_005 = np.asarray([intra_by_metric_dose[mn][0.05][dk] for dk in st_drugs])
            intra_05 = np.asarray([intra_by_metric_dose[mn][0.5][dk] for dk in st_drugs])
            intra_5 = np.asarray([intra_by_metric_dose[mn][5.0][dk] for dk in st_drugs])
            intra_mean3 = (intra_005 + intra_05 + intra_5) / 3.0

            pairs_out: dict[str, Any] = {}
            for pl, d_a, d_b in dose_pairs:
                cross_arr = np.asarray(
                    [inter_by_metric_pair[mn][pl][dk]["cross_i_neq_j"] for dk in st_drugs]
                )
                same_arr = np.asarray(
                    [
                        inter_by_metric_pair[mn][pl][dk]["same_cell_i_eq_j_diagnostic"]
                        for dk in st_drugs
                    ]
                )
                intra_ab = 0.5 * (
                    np.asarray([intra_by_metric_dose[mn][d_a][dk] for dk in st_drugs])
                    + np.asarray([intra_by_metric_dose[mn][d_b][dk] for dk in st_drugs])
                )
                pairs_out[pl] = {
                    "inter_dose_i_neq_j": _summarize_scalar_stats(cross_arr),
                    "same_cell_i_eq_j_diagnostic": _summarize_scalar_stats(same_arr),
                    "median_ratio_vs_intra_0_5_uM": _safe_float(
                        np.median(cross_arr / (intra_05 + 1e-12))
                    ),
                    "median_ratio_vs_intra_pair_pooled": _safe_float(
                        np.median(cross_arr / (intra_ab + 1e-12))
                    ),
                    "median_ratio_vs_intra_all3_mean": _safe_float(
                        np.median(cross_arr / (intra_mean3 + 1e-12))
                    ),
                    "wilcoxon_inter_gt_intra_0_5_uM": _safe_wilcoxon(
                        cross_arr, intra_05, alternative="greater"
                    ),
                    "wilcoxon_inter_gt_intra_pair_pooled": _safe_wilcoxon(
                        cross_arr, intra_ab, alternative="greater"
                    ),
                    "wilcoxon_inter_gt_intra_all3_mean": _safe_wilcoxon(
                        cross_arr, intra_mean3, alternative="greater"
                    ),
                }
            st_db[mn] = {
                "intra_dose_noise_floors_i_lt_j": {
                    "0.05_uM": _summarize_scalar_stats(intra_005),
                    "0.5_uM": _summarize_scalar_stats(intra_05),
                    "5.0_uM": _summarize_scalar_stats(intra_5),
                    "mean_of_3_doses": _summarize_scalar_stats(intra_mean3),
                },
                "inter_dose_pairs": pairs_out,
            }
        dose_blindness_by_stratum[st_name] = st_db

    # 4. Format-String Control ("5 uM" vs "5.0 uM", exact 10 drugs, Adjustment #1 i != j symmetry).
    fmt_drugs = list(GATE_C_FORMAT_CONTROL_DRUGS)
    fmt_amp: dict[str, Any] = {}
    for m_name, getter in (
        ("l2_norm_residual_delta", lambda pr: float(np.linalg.norm(pr["mean_residual_delta"]))),
        ("l2_norm_predicted_lfc", lambda pr: float(np.linalg.norm(pr["mean_predicted_lfc"]))),
        ("stage1_mean_n_unique_degs", lambda pr: float(pr["mean_n_unique_degs"])),
        ("stage1_w_bar_l2_norm", lambda pr: float(pr["w_bar_l2_norm"])),
    ):
        v_5 = np.asarray([getter(p5[dk]) for dk in fmt_drugs], dtype=np.float64)
        v_50 = np.asarray([getter(pfmt[dk]) for dk in fmt_drugs], dtype=np.float64)
        fmt_amp[m_name] = {
            "label_5_uM": _summarize_scalar_stats(v_5),
            "label_5_0_uM": _summarize_scalar_stats(v_50),
            "median_ratio_5_0_over_5": _safe_float(np.median(v_50 / (v_5 + 1e-12))),
            "wilcoxon_two_sided": _safe_wilcoxon(v_50, v_5, alternative="two-sided"),
        }

    fmt_dists: dict[str, Any] = {}
    for mn, field, fn in dist_specs:
        cross_v: list[float] = []
        intra_5_v: list[float] = []
        intra_50_v: list[float] = []
        intra_pool_v: list[float] = []
        same_v: list[float] = []
        for dk in fmt_drugs:
            comp = compute_symmetric_cross_cell_comparison(
                list(p5[dk][field]), list(pfmt[dk][field]), fn
            )
            cross_v.append(float(comp["cross_i_neq_j_mean"]))
            intra_5_v.append(float(comp["intra_a_i_lt_j_mean"]))
            intra_50_v.append(float(comp["intra_b_i_lt_j_mean"]))
            intra_pool_v.append(float(comp["intra_pooled_i_lt_j_mean"]))
            same_v.append(float(comp["same_cell_i_eq_j_diagnostic"]))
        c_arr = np.asarray(cross_v, dtype=np.float64)
        i5_arr = np.asarray(intra_5_v, dtype=np.float64)
        i50_arr = np.asarray(intra_50_v, dtype=np.float64)
        ip_arr = np.asarray(intra_pool_v, dtype=np.float64)
        fmt_dists[mn] = {
            "cross_format_i_neq_j": _summarize_scalar_stats(c_arr),
            "intra_5_uM_i_lt_j": _summarize_scalar_stats(i5_arr),
            "intra_5_0_uM_i_lt_j": _summarize_scalar_stats(i50_arr),
            "intra_pooled_i_lt_j": _summarize_scalar_stats(ip_arr),
            "same_cell_i_eq_j_diagnostic": _summarize_scalar_stats(same_v),
            "median_ratio_cross_over_intra_5_uM": _safe_float(
                np.median(c_arr / (i5_arr + 1e-12))
            ),
            "median_ratio_cross_over_intra_pooled": _safe_float(
                np.median(c_arr / (ip_arr + 1e-12))
            ),
            "wilcoxon_cross_gt_intra_5_uM": _safe_wilcoxon(c_arr, i5_arr, alternative="greater"),
            "wilcoxon_cross_gt_intra_pooled": _safe_wilcoxon(c_arr, ip_arr, alternative="greater"),
        }

    # 5. 1:1 Concordance against experimental Tahoe-100M (fold-change corr + Dual-Scale 3x3).
    eps_r = 1e-12
    fold_corr_by_stratum: dict[str, Any] = {}
    for st_name in (
        "global",
        "intracellular_oncology",
        "neuro_cardiovascular",
        "anti_infective_other",
    ):
        st_drugs = strata_map[st_name]
        real_folds = np.asarray(
            [real_tahoe_l2[5.0][dk] / (real_tahoe_l2[0.05][dk] + eps_r) for dk in st_drugs],
            dtype=np.float64,
        )
        st_fc: dict[str, Any] = {"n_drugs": len(st_drugs)}
        for m_name in (
            "l2_norm_residual_delta",
            "l2_norm_predicted_lfc",
            "stage1_mean_n_unique_degs",
            "stage1_w_bar_l2_norm",
        ):
            pred_folds = np.asarray(
                [
                    cg_scalars[m_name][5.0][dk] / (cg_scalars[m_name][0.05][dk] + eps_r)
                    for dk in st_drugs
                ],
                dtype=np.float64,
            )
            st_fc[m_name] = {
                "spearman": _safe_spearman_with_pvalue(pred_folds, real_folds),
                "pearson": _safe_pearson_with_pvalue(pred_folds, real_folds),
            }
        fold_corr_by_stratum[st_name] = st_fc

    # Dual-Scale 3x3 dose-vs-dose matrix (Adjustment #3) on exact 2,000 HVG intersection.
    real_all_hvg: dict[float, np.ndarray] = {}
    real_panel_rows: dict[float, list[int]] = {}
    pred_res_hvg: dict[float, np.ndarray] = {}
    pred_lfc_hvg: dict[float, np.ndarray] = {}
    for d in GATE_C_DOSES_UM:
        cat = tahoe_per_dose[d]
        cat_pos = {nm: i for i, nm in enumerate(cat.drugs)}
        real_all_hvg[d] = np.asarray(cat.lfc_f16[:, hvg_2k_idx], dtype=np.float64)
        real_panel_rows[d] = [cat_pos[panel_to_tahoe_name[dk]] for dk in drugs_40]
        pred_res_hvg[d] = np.stack(
            [dose_profs[d][dk]["mean_residual_delta"][hvg_19k_idx] for dk in drugs_40], axis=0
        )
        pred_lfc_hvg[d] = np.stack(
            [dose_profs[d][dk]["mean_predicted_lfc"][hvg_19k_idx] for dk in drugs_40], axis=0
        )

    dual_scale_3x3 = {
        "n_hvg_intersection": len(hvg_shared_genes),
        "n_tahoe_cell_eval_genes": len(tahoe_2k_genes),
        "residual_delta": compute_dual_scale_dose_matrix(
            pred_res_hvg, real_all_hvg, real_panel_rows, doses=GATE_C_DOSES_UM
        ),
        "predicted_lfc": compute_dual_scale_dose_matrix(
            pred_lfc_hvg, real_all_hvg, real_panel_rows, doses=GATE_C_DOSES_UM
        ),
    }

    # 6. Szalai cytotoxicity stress scaling with dose (frozen v0.1 tahoe_solid anchors!).
    if (indices_root / "tahoe_solid" / "manifest.json").is_file():
        tahoe_idx_dir = indices_root / "tahoe_solid"
    elif (indices_root / "v0.1" / "tahoe_solid" / "manifest.json").is_file():
        tahoe_idx_dir = indices_root / "v0.1" / "tahoe_solid"
    else:
        raise FileNotFoundError(
            f"Frozen v0.1 tahoe_solid index not found under {indices_root} or "
            f"{indices_root / 'v0.1'}"
        )

    with ContextIndex.from_dir(tahoe_idx_dir, expected_context_id="tahoe_solid") as tahoe_idx:
        frozen_axes = v2cpu.compute_decoupled_szalai_axes(
            tahoe_idx.stage1_csc.tocsr(), tahoe_idx.gene_vocab, tahoe_idx.metadata.modality
        )
    szalai_anchors = {
        ax: {
            "ref_median": float(frozen_axes[ax]["ref_median"]),
            "ref_mad": float(frozen_axes[ax]["ref_mad"]),
            "ref_scale": float(frozen_axes[ax]["ref_scale"]),
            "ref_modality": str(frozen_axes[ax]["ref_modality"]),
            "ref_n_drugs": int(frozen_axes[ax]["ref_n_drugs"]),
        }
        for ax in ("szalai_combined", "acute_stress_z", "prolif_arrest_z")
    }

    szalai_scores_by_dose: dict[float, dict[str, dict[str, dict[str, float]]]] = {
        d: {
            dk: score_stage1_w_bar_decoupled_szalai(dose_profs[d][dk]["w_bar"], szalai_anchors)
            for dk in drugs_40
        }
        for d in GATE_C_DOSES_UM
    }

    szalai_by_stratum: dict[str, Any] = {}
    for st_name, st_drugs in strata_map.items():
        st_sz: dict[str, Any] = {"n_drugs": len(st_drugs)}
        for ax in ("szalai_combined", "acute_stress_z", "prolif_arrest_z"):
            z005 = np.asarray(
                [szalai_scores_by_dose[0.05][dk][ax]["z"] for dk in st_drugs], dtype=np.float64
            )
            z05 = np.asarray(
                [szalai_scores_by_dose[0.5][dk][ax]["z"] for dk in st_drugs], dtype=np.float64
            )
            z5 = np.asarray(
                [szalai_scores_by_dose[5.0][dk][ax]["z"] for dk in st_drugs], dtype=np.float64
            )
            st_sz[ax] = {
                "by_dose": {
                    "0.05_uM": {
                        **_summarize_scalar_stats(z005),
                        "n_gt_2": int(np.sum(z005 > STRESS_ALERT_Z)),
                        "n_gt_3": int(np.sum(z005 > STRESS_HIGH_Z)),
                    },
                    "0.5_uM": {
                        **_summarize_scalar_stats(z05),
                        "n_gt_2": int(np.sum(z05 > STRESS_ALERT_Z)),
                        "n_gt_3": int(np.sum(z05 > STRESS_HIGH_Z)),
                    },
                    "5.0_uM": {
                        **_summarize_scalar_stats(z5),
                        "n_gt_2": int(np.sum(z5 > STRESS_ALERT_Z)),
                        "n_gt_3": int(np.sum(z5 > STRESS_HIGH_Z)),
                    },
                },
                "gt_5_over_005_rate": _safe_float(np.mean(z5 > z005)),
                "wilcoxon_005_less_5": _safe_wilcoxon(z005, z5, alternative="less"),
                "wilcoxon_005_less_05": _safe_wilcoxon(z005, z05, alternative="less"),
                "wilcoxon_05_less_5": _safe_wilcoxon(z05, z5, alternative="less"),
            }
        szalai_by_stratum[st_name] = st_sz

    # Compact per-drug table for complete scientific transparency.
    per_drug_table: list[dict[str, Any]] = []
    for dk in drugs_40:
        per_drug_table.append(
            {
                "drug": dk,
                "tahoe_drug_name": panel_to_tahoe_name[dk],
                "drug_stratum": str(p05[dk]["task_meta"].get("drug_stratum") or ""),
                "moa": p05[dk]["task_meta"].get("moa"),
                "pred_res_l2_005": _safe_float(cg_scalars["l2_norm_residual_delta"][0.05][dk]),
                "pred_res_l2_05": _safe_float(cg_scalars["l2_norm_residual_delta"][0.5][dk]),
                "pred_res_l2_5": _safe_float(cg_scalars["l2_norm_residual_delta"][5.0][dk]),
                "pred_res_fold_5_over_005": _safe_float(
                    cg_scalars["l2_norm_residual_delta"][5.0][dk]
                    / (cg_scalars["l2_norm_residual_delta"][0.05][dk] + eps_r)
                ),
                "pred_s1_n_degs_005": _safe_float(
                    cg_scalars["stage1_mean_n_unique_degs"][0.05][dk]
                ),
                "pred_s1_n_degs_05": _safe_float(cg_scalars["stage1_mean_n_unique_degs"][0.5][dk]),
                "pred_s1_n_degs_5": _safe_float(cg_scalars["stage1_mean_n_unique_degs"][5.0][dk]),
                "real_tahoe_l2_005": _safe_float(real_tahoe_l2[0.05][dk]),
                "real_tahoe_l2_05": _safe_float(real_tahoe_l2[0.5][dk]),
                "real_tahoe_l2_5": _safe_float(real_tahoe_l2[5.0][dk]),
                "real_tahoe_fold_5_over_005": _safe_float(
                    real_tahoe_l2[5.0][dk] / (real_tahoe_l2[0.05][dk] + eps_r)
                ),
                "inter_005_5_one_minus_cos_i_neq_j": _safe_float(
                    inter_by_metric_pair["one_minus_cos_residual_delta"]["0.05_vs_5.0"][dk][
                        "cross_i_neq_j"
                    ]
                ),
                "intra_05_one_minus_cos_i_lt_j": _safe_float(
                    intra_by_metric_dose["one_minus_cos_residual_delta"][0.5][dk]
                ),
                "szalai_combined_z_005": _safe_float(
                    szalai_scores_by_dose[0.05][dk]["szalai_combined"]["z"]
                ),
                "szalai_combined_z_05": _safe_float(
                    szalai_scores_by_dose[0.5][dk]["szalai_combined"]["z"]
                ),
                "szalai_combined_z_5": _safe_float(
                    szalai_scores_by_dose[5.0][dk]["szalai_combined"]["z"]
                ),
            }
        )

    return {
        "gate": "gate_c_gpu_dose_response_and_tahoe_concordance",
        "domain_status": "in_distribution_tahoe_100m",
        "scientific_scope_note": (
            "All 40 Gate C drugs are drawn from K_shared=262 present in Tahoe-100M, which is "
            "part of google/cellgemma-e4b's fine-tuning corpus. Gate C evaluates genuine "
            "conditioning on the 'Concentration:' prompt field (non-dose-blindness, format-string "
            "invariance, monotonicity, and in-distribution Tahoe-100M dose concordance), not "
            "unseen-molecule dose extrapolation."
        ),
        "elapsed_seconds": _safe_float(time.perf_counter() - t0),
        "n_drugs_total": len(drugs_40),
        "doses_uM": list(GATE_C_DOSES_UM),
        "strata_counts": {k: len(v) for k, v in strata_map.items()},
        "tahoe_experimental_ingest_summary": tahoe_agg["ingest_summary"],
        "amplitude_monotonicity_by_stratum": amplitude_monotonicity,
        "dose_blindness_symmetric_i_neq_j": dose_blindness_by_stratum,
        "format_string_control_5_vs_5_0_uM": {
            "n_drugs": len(fmt_drugs),
            "drugs": fmt_drugs,
            "amplitude_comparison": fmt_amp,
            "symmetric_i_neq_j_distance_comparison": fmt_dists,
        },
        "tahoe_100m_concordance": {
            "fold_change_5_over_005_correlation": fold_corr_by_stratum,
            "dual_scale_3x3_dose_matrix": dual_scale_3x3,
        },
        "szalai_cytotoxicity_dose_scaling": {
            "frozen_v01_tahoe_solid_anchors": szalai_anchors,
            "by_stratum": szalai_by_stratum,
        },
        "per_drug_audit": per_drug_table,
    }


def evaluate_v2_g2_decisions(
    *,
    gate_b1: Mapping[str, Any],
    gate_b2a: Mapping[str, Any],
    gate_b2b: Mapping[str, Any],
    gate_c: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate pre-registered PASS / PARTIAL / FAIL verdicts and v0.2 implications."""
    # --- Gate B1 ---
    b1_rpe1 = gate_b1["intra_context_primary_direct_plus_ensg"]["rpe1"]
    b1_spec = gate_b1["cell_context_specificity_primary_direct_plus_ensg"]
    rpe1_pds_cos = float(b1_rpe1["pds"]["residual_delta_cosine"]["mean_pds"])
    rpe1_sp150 = float(
        b1_rpe1["delta_correlations"]["residual_delta"]["spearman_top150_exp_degs"]["mean"]
    )
    rpe1_beats_base_p = float(
        b1_rpe1["delta_correlations"]["wilcoxon_vs_mean_delta_global_baseline"][
            "predicted_lfc_gt_baseline_spearman_top150"
        ]["pvalue"]
    )
    w_rpe1_on_rpe1_p = float(
        b1_spec["wilcoxon_paired_specificity_tests"][
            "rpe1_pred_gt_k562_pred_on_real_rpe1_res_spearman_top150"
        ]["pvalue"]
    )
    w_k562_on_k562_p = float(
        b1_spec["wilcoxon_paired_specificity_tests"][
            "k562_pred_gt_rpe1_pred_on_real_k562_res_spearman_top150"
        ]["pvalue"]
    )
    td_top300_med = float(
        b1_spec["tissue_difference_row_robust_z_residual_delta"][
            "top300_tissue_divergent_spearman"
        ]["median"]
    )
    td_top300_p = float(
        b1_spec["tissue_difference_row_robust_z_residual_delta"][
            "wilcoxon_top300_spearman_gt_zero"
        ]["pvalue"]
    )

    b1_fidelity_pass = rpe1_pds_cos >= 0.70 and rpe1_sp150 >= 0.25 and rpe1_beats_base_p < 0.05
    b1_fidelity_partial = (rpe1_pds_cos >= 0.60 or rpe1_sp150 >= 0.15) and rpe1_beats_base_p < 0.05
    b1_spec_both = w_rpe1_on_rpe1_p < 0.05 and w_k562_on_k562_p < 0.05
    b1_td_pass = td_top300_med > 0.10 and td_top300_p < 0.05

    if b1_fidelity_pass and b1_spec_both and b1_td_pass:
        b1_verdict = "PASS"
    elif b1_fidelity_partial or b1_fidelity_pass:
        b1_verdict = "PARTIAL"
    else:
        b1_verdict = "FAIL"

    # Secondary RPE1 Stage-1-only drug probe verdict.
    s1_probe = gate_b1["secondary_rpe1_drug_stage1_only_probe"]["symmetric_i_neq_j_vs_intra_noise"]
    probe_rbo_p = float(
        s1_probe["top50_rbo_09_norm"]["wilcoxon_cross_lt_intra_tahoe_native"]["pvalue"]
    )
    probe_w_p = float(s1_probe["w_bar_cosine"]["wilcoxon_cross_lt_intra_tahoe_native"]["pvalue"])
    probe_cross_rbo = float(s1_probe["top50_rbo_09_norm"]["cross_i_neq_j"]["median"])
    probe_intra_rbo = float(s1_probe["top50_rbo_09_norm"]["intra_tahoe_native_i_lt_j"]["median"])
    b1_sec_verdict = (
        "PASS"
        if (probe_rbo_p < 0.05 and probe_w_p < 0.05 and probe_cross_rbo < probe_intra_rbo)
        else ("PARTIAL" if (probe_rbo_p < 0.05 or probe_w_p < 0.05) else "FAIL")
    )

    # --- Gate B2a & Gate B2b ---
    def _eval_b2(b2_block: Mapping[str, Any]) -> dict[str, Any]:
        oi_m = b2_block["order_invariance"]["metrics"]
        ret_cos_ceil = float(oi_m["residual_delta_cosine"]["retention_vs_ceiling"]["median"])
        ret_rbo_ceil = float(oi_m["top50_rbo_09_norm"]["retention_vs_ceiling"]["median"])
        p1_order = ret_cos_ceil >= 0.85 and ret_rbo_ceil >= 0.80

        ret_b = b2_block["overall"]["dual_component_retention"]
        med_min_ret = float(ret_b["min_retention_sign_match"]["median"])
        med_dom = float(ret_b["dominance_ratio_sign_match"]["median"])
        p2_dual = med_min_ret >= 0.40 and med_dom <= 0.45

        ols_b = b2_block["overall"]["nonadditive_reproducibility_disjoint_i_neq_j"][
            "residual_delta"
        ]["res_ols"]
        med_ols_rho_act = float(ols_b["active_union_degs_spearman_per_pair_median"]["median"])
        ols_act_p = float(ols_b["wilcoxon_active_union_spearman_gt_zero"]["pvalue"])
        med_ols_rho_full = float(ols_b["full_vocab_spearman_per_pair_median"]["median"])
        ols_full_p = float(ols_b["wilcoxon_full_spearman_gt_zero"]["pvalue"])
        p3_nonadditive = (med_ols_rho_act >= 0.15 and ols_act_p < 0.05) or (
            med_ols_rho_full >= 0.15 and ols_full_p < 0.05
        )

        n_passed = int(p1_order) + int(p2_dual) + int(p3_nonadditive)
        if n_passed == 3:
            verdict = "PASS"
            classification = "reproducible_nonadditive_model_residual"
        elif (p1_order and p2_dual) or n_passed >= 2:
            verdict = "PARTIAL"
            classification = (
                "linear_composition_only" if (p1_order and p2_dual) else "partial_asymmetric_signal"
            )
        else:
            verdict = "FAIL"
            classification = "single_component_or_order_collapse"

        return {
            "verdict": verdict,
            "classification": classification,
            "wet_lab_combinatorial_ground_truth_benchmarked": False,
            "scientific_scope_note": (
                "Gate B2 evaluates internal model order invariance, dual-component retention, and "
                "cross-repeat/cell (i != j) reproducibility + pair-specificity of the orthogonal "
                "OLS non-additive residual in CellGemma. Zero wet-lab combinatorial transcriptomes "
                "(e.g., Norman 2019 / DrugComb / EmeraldBay) were benchmarked here; biological "
                "epistasis or pharmacological synergy cannot be claimed without external wet-lab "
                "validation."
            ),
            "pillars": {
                "order_invariance_passed": p1_order,
                "dual_component_retention_passed": p2_dual,
                "reproducible_nonadditive_ols_passed": p3_nonadditive,
            },
            "observed": {
                "order_invariance_res_cos_retention_median": ret_cos_ceil,
                "order_invariance_top50_rbo_retention_median": ret_rbo_ceil,
                "dual_min_retention_sign_match_median": med_min_ret,
                "dual_dominance_ratio_median": med_dom,
                "ols_residual_active_union_spearman_median": med_ols_rho_act,
                "ols_residual_active_union_wilcoxon_p": ols_act_p,
                "ols_residual_full_spearman_median": med_ols_rho_full,
                "ols_residual_full_wilcoxon_p": ols_full_p,
            },
            "criteria": {
                "pillar1_order_invariance": (
                    "median i!=j retention_vs_ceiling >= 0.85 (res_cos) AND >= 0.80 (top50 RBO)"
                ),
                "pillar2_dual_retention": (
                    "median min(ret_A, ret_B) >= 0.40 AND median dominance_ratio <= 0.45"
                ),
                "pillar3_reproducible_nonadditive_model_residual": (
                    "disjoint i!=j OLS residual median rho >= 0.15 AND Wilcoxon p < 0.05 "
                    "(internal model consistency only; no wet-lab combinatorial ground truth)"
                ),
            },
        }

    b2a_dec = _eval_b2(gate_b2a)
    b2b_dec = _eval_b2(gate_b2b)

    if b1_verdict == "PASS" and b2a_dec["verdict"] == "PASS" and b2b_dec["verdict"] == "PASS":
        b_overall = "PASS"
    elif b1_verdict == "FAIL" and b2a_dec["verdict"] == "FAIL" and b2b_dec["verdict"] == "FAIL":
        b_overall = "FAIL"
    else:
        b_overall = "PARTIAL"

    # --- Gate C ---
    c_db_global = gate_c["dose_blindness_symmetric_i_neq_j"]["global"]
    c_cos_005_5 = c_db_global["one_minus_cos_residual_delta"]["inter_dose_pairs"]["0.05_vs_5.0"]
    c_l2_005_5 = c_db_global["l2_residual_delta"]["inter_dose_pairs"]["0.05_vs_5.0"]
    c_shift_ratio_cos = float(c_cos_005_5["median_ratio_vs_intra_0_5_uM"])
    c_shift_p_cos = float(c_cos_005_5["wilcoxon_inter_gt_intra_0_5_uM"]["pvalue"])
    c_shift_ratio_l2 = float(c_l2_005_5["median_ratio_vs_intra_0_5_uM"])
    c_shift_p_l2 = float(c_l2_005_5["wilcoxon_inter_gt_intra_0_5_uM"]["pvalue"])
    c_p1_non_blind = (c_shift_p_cos < 0.05 and c_shift_ratio_cos >= 1.15) or (
        c_shift_p_l2 < 0.05 and c_shift_ratio_l2 >= 1.15
    )

    fmt_ctrl = gate_c["format_string_control_5_vs_5_0_uM"]
    fmt_ratio_cos = float(
        fmt_ctrl["symmetric_i_neq_j_distance_comparison"]["one_minus_cos_residual_delta"][
            "median_ratio_cross_over_intra_5_uM"
        ]
    )
    fmt_p_cos = float(
        fmt_ctrl["symmetric_i_neq_j_distance_comparison"]["one_minus_cos_residual_delta"][
            "wilcoxon_cross_gt_intra_5_uM"
        ]["pvalue"]
    )
    fmt_amp_ratio = float(
        fmt_ctrl["amplitude_comparison"]["l2_norm_residual_delta"]["median_ratio_5_0_over_5"]
    )
    c_p2_fmt_invariant = (fmt_ratio_cos < 1.15 or fmt_p_cos >= 0.05) and (
        0.90 <= fmt_amp_ratio <= 1.10
    )

    mono_glob = gate_c["amplitude_monotonicity_by_stratum"]["global"]["l2_norm_residual_delta"]
    mono_onc = gate_c["amplitude_monotonicity_by_stratum"]["intracellular_oncology"][
        "l2_norm_residual_delta"
    ]
    c_gt_glob = float(mono_glob["gt_5_over_005_rate"])
    c_p_glob = float(mono_glob["wilcoxon_005_less_5"]["pvalue"])
    c_gt_onc = float(mono_onc["gt_5_over_005_rate"])
    c_p_onc = float(mono_onc["wilcoxon_005_less_5"]["pvalue"])
    c_p3_monotonic = (c_gt_glob >= 0.60 and c_p_glob < 0.05) or (
        c_gt_onc >= 0.65 and c_p_onc < 0.05
    )

    fc_glob = gate_c["tahoe_100m_concordance"]["fold_change_5_over_005_correlation"]["global"][
        "l2_norm_residual_delta"
    ]["spearman"]
    fc_onc = gate_c["tahoe_100m_concordance"]["fold_change_5_over_005_correlation"][
        "intracellular_oncology"
    ]["l2_norm_residual_delta"]["spearman"]
    m2_3x3 = gate_c["tahoe_100m_concordance"]["dual_scale_3x3_dose_matrix"]["residual_delta"][
        "pooled_across_doses_col_then_row_zscore"
    ]["paired_dose_specificity_tests"]
    c_3x3_high_p = float(m2_3x3["pred_high_gt_pred_low_on_real_high_cosine"]["pvalue"])
    c_p4_concordance = (
        (float(fc_glob["rho"]) >= 0.25 and float(fc_glob["pvalue"]) < 0.05)
        or (float(fc_onc["rho"]) >= 0.25 and float(fc_onc["pvalue"]) < 0.05)
        or (c_3x3_high_p < 0.05)
    )

    if c_p1_non_blind and c_p2_fmt_invariant and c_p3_monotonic and c_p4_concordance:
        c_verdict = "PASS"
    elif c_p1_non_blind and c_p3_monotonic:
        c_verdict = "PARTIAL"
    else:
        c_verdict = "FAIL"

    # v0.2 architectural implications directly linked to measured verdicts.
    v0_2_impl = {
        "rpe1_non_tumor_context": (
            "Include experimental Replogle RPE1 (CC-BY-4.0) as primary non-tumor CRISPRi context "
            "and support CellGemma RPE1 CRISPRi in-distribution inference with explicit "
            "domain_status='in_distribution' labeling."
            if b1_verdict == "PASS"
            else (
                "Prefer experimental Replogle RPE1 (CC-BY-4.0) as primary non-tumor CRISPRi "
                "reference; treat CellGemma RPE1 predictions as secondary/diagnostic with "
                "explicit cell-context caveats."
            )
        ),
        "rpe1_drug_stage1_probe": (
            "CellGemma Stage 1 drug outputs shift significantly when conditioned on rpe1_renorm "
            "vs tahoe_native; however, ZERO Stage 2 decoder exists for RPE1 small molecules, so "
            "keep cross-assay RPE1 drug inference Stage-1-only and experimental."
            if b1_sec_verdict in ("PASS", "PARTIAL")
            else (
                "Do NOT claim RPE1-specific small-molecule modeling via rpe1_renorm; Stage 1 "
                "outputs do not meaningfully diverge from tahoe_native beyond repeat noise."
            )
        ),
        "combinatorial_dual_crispr_b2a": (
            f"Gate B2a verdict={b2a_dec['verdict']} ({b2a_dec['classification']}). "
            + (
                "Zero-shot dual-CRISPRi on K562 exhibits order-invariant dual retention and a "
                "reproducible non-additive model residual beyond linear OLS projection; viable "
                "for on-demand GPU combinatorial Mode A while exposing the OLS linear-null "
                "baseline and flagging that biological epistasis requires wet-lab validation."
                if b2a_dec["verdict"] == "PASS"
                else (
                    "Zero-shot dual-CRISPRi behaves primarily as order-invariant linear / "
                    "subadditive composition without a strong reproducible non-additive model "
                    "residual above threshold; expose OLS linear-null comparison and a wet-lab "
                    "validation caveat alongside any on-demand GPU combination."
                    if b2a_dec["verdict"] == "PARTIAL"
                    else "Defer zero-shot dual-CRISPRi due to order or single-component collapse."
                )
            )
        ),
        "combinatorial_dual_drug_b2b": (
            f"Gate B2b verdict={b2b_dec['verdict']} ({b2b_dec['classification']}). "
            + (
                "Zero-shot dual-drug on Tahoe exhibits order-invariant dual retention and a "
                "reproducible, pair-specific non-additive model residual beyond linear OLS "
                "projection; viable for on-demand GPU combo screening while always exposing the "
                "OLS linear-null baseline and flagging that biological synergy requires external "
                "wet-lab validation."
                if b2b_dec["verdict"] == "PASS"
                else (
                    "Zero-shot dual-drug provides usable linear composition without a strong "
                    "reproducible non-additive model residual; always report OLS linear-mixture "
                    "baseline and avoid claiming synergy without wet-lab confirmation."
                    if b2b_dec["verdict"] == "PARTIAL"
                    else (
                        "Defer zero-shot dual-drug combinations due to order or component collapse."
                    )
                )
            )
        ),
        "dose_response_indexing_gate_c": (
            f"Gate C verdict={c_verdict}. "
            + (
                "CellGemma is genuinely dose-responsive and concordant with Tahoe-100M; support "
                "on-demand multi-dose GPU curves while keeping experimental Tahoe-100M "
                "(0.05/0.5/5.0 uM) as primary ground-truth multi-dose catalog."
                if c_verdict == "PASS"
                else (
                    "CellGemma exhibits internal dose sensitivity/monotonicity but limited 1:1 "
                    "experimental Tahoe-100M dose concordance; keep v0.2 generative index at "
                    "single 0.5 uM dose and rely on experimental Tahoe-100M (CC0-1.0) for "
                    "multi-dose pharmacology."
                    if c_verdict == "PARTIAL"
                    else (
                        "CellGemma is dose-blind or non-monotonic across 0.05->0.5->5.0 uM; DO NOT "
                        "build multi-dose CellGemma GPU indices — rely strictly on experimental "
                        "Tahoe-100M for dose-response analysis."
                    )
                )
            )
        ),
    }

    return {
        "gate_b1_verdict": {
            "verdict": b1_verdict,
            "domain_status": "in_distribution",
            "pillars": {
                "rpe1_in_distribution_fidelity_passed": b1_fidelity_pass,
                "bidirectional_2x2_cell_specificity_passed": b1_spec_both,
                "tissue_difference_correlation_passed": b1_td_pass,
            },
            "observed": {
                "rpe1_pds_residual_delta_cosine": rpe1_pds_cos,
                "rpe1_mean_res_spearman_top150": rpe1_sp150,
                "rpe1_lfc_gt_mean_delta_baseline_wilcoxon_p": rpe1_beats_base_p,
                "wilcoxon_rpe1_gt_k562_on_real_rpe1_p": w_rpe1_on_rpe1_p,
                "wilcoxon_k562_gt_rpe1_on_real_k562_p": w_k562_on_k562_p,
                "tissue_diff_top300_spearman_median": td_top300_med,
                "tissue_diff_top300_wilcoxon_p": td_top300_p,
            },
            "criteria": {
                "PASS": (
                    "RPE1 PDS_cos >= 0.70 AND top-150 res Spearman >= 0.25 (beats baseline p<0.05) "
                    "AND both 2x2 Wilcoxon specificity tests p<0.05 AND tissue-diff top-300 "
                    "median rho > 0.10 (p<0.05)"
                ),
                "PARTIAL": (
                    "Beats chance & baseline (PDS_cos >= 0.60 or top-150 Spearman >= 0.15, p<0.05) "
                    "without passing all specificity/tissue-difference criteria"
                ),
                "FAIL": "Fails to beat chance/baseline in RPE1",
            },
        },
        "gate_b1_secondary_rpe1_drug_stage1_verdict": {
            "verdict": b1_sec_verdict,
            "observed": {
                "cross_i_neq_j_top50_rbo_median": probe_cross_rbo,
                "intra_tahoe_top50_rbo_median": probe_intra_rbo,
                "wilcoxon_cross_lt_intra_tahoe_rbo_p": probe_rbo_p,
                "wilcoxon_cross_lt_intra_tahoe_w_bar_cos_p": probe_w_p,
            },
        },
        "gate_b2a_verdict": b2a_dec,
        "gate_b2b_verdict": b2b_dec,
        "gate_b_overall_verdict": {
            "verdict": b_overall,
            "components": {
                "gate_b1": b1_verdict,
                "gate_b1_secondary_rpe1_drug_stage1": b1_sec_verdict,
                "gate_b2a_dual_crispr": b2a_dec["verdict"],
                "gate_b2b_dual_drug": b2b_dec["verdict"],
            },
        },
        "gate_c_verdict": {
            "verdict": c_verdict,
            "pillars": {
                "non_dose_blind_i_neq_j_passed": c_p1_non_blind,
                "format_string_invariant_passed": c_p2_fmt_invariant,
                "amplitude_monotonicity_passed": c_p3_monotonic,
                "tahoe_100m_concordance_passed": c_p4_concordance,
            },
            "observed": {
                "inter_005_5_over_intra_05_cos_dist_ratio_median": c_shift_ratio_cos,
                "inter_005_5_gt_intra_05_cos_dist_wilcoxon_p": c_shift_p_cos,
                "inter_005_5_over_intra_05_l2_dist_ratio_median": c_shift_ratio_l2,
                "inter_005_5_gt_intra_05_l2_dist_wilcoxon_p": c_shift_p_l2,
                "format_5_0_vs_5_cos_dist_ratio_median": fmt_ratio_cos,
                "format_5_0_vs_5_cos_dist_wilcoxon_p": fmt_p_cos,
                "format_5_0_over_5_l2_amp_ratio_median": fmt_amp_ratio,
                "global_res_l2_gt_5_over_005_rate": c_gt_glob,
                "global_res_l2_wilcoxon_005_less_5_p": c_p_glob,
                "oncology_res_l2_gt_5_over_005_rate": c_gt_onc,
                "oncology_res_l2_wilcoxon_005_less_5_p": c_p_onc,
                "global_fold_change_spearman_rho": float(fc_glob["rho"]),
                "global_fold_change_spearman_p": float(fc_glob["pvalue"]),
                "oncology_fold_change_spearman_rho": float(fc_onc["rho"]),
                "oncology_fold_change_spearman_p": float(fc_onc["pvalue"]),
                "dual_scale_3x3_pooled_pred5_gt_pred005_on_real5_p": c_3x3_high_p,
            },
            "criteria": {
                "pillar1_non_dose_blind": (
                    "0.05 vs 5.0 uM i!=j distance / intra 0.5 uM >= 1.15 AND Wilcoxon p < 0.05"
                ),
                "pillar2_format_invariant": (
                    "('5 uM' vs '5.0 uM' ratio < 1.15 or p >= 0.05) AND amp ratio in [0.90, 1.10]"
                ),
                "pillar3_monotonicity": (
                    "res_delta L2 gt_5_over_005 >= 0.60 globally (p<0.05) OR "
                    ">= 0.65 oncology (p<0.05)"
                ),
                "pillar4_tahoe_concordance": (
                    "fold-change Spearman >= 0.25 (p<0.05) OR "
                    "3x3 pred_5 > pred_0.05 on real_5 (p<0.05)"
                ),
            },
        },
        "v0_2_architectural_implication": v0_2_impl,
    }


def analyze_v2_gpu_gates(
    *,
    work_dir: Path = DEFAULT_WORK_DIR,
    v2_cache: Path = DEFAULT_V2_CACHE,
    indices_root: Path = DEFAULT_INDICES_ROOT,
    output_path: Path = DEFAULT_OUTPUT,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Run complete 100% CPU offline analysis for V2-G2 (Gates B1, B2a, B2b, C)."""
    import importlib.metadata
    import platform

    import pyarrow as pa
    import scipy

    from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE

    t_total = time.perf_counter()
    manifests_dir = work_dir / "manifests"
    manifest_path = manifests_dir / "manifest.json"
    plan_summary_path = work_dir / "plan_summary.json"
    smoke_results_path = work_dir / "smoke_results.json"
    run_summary_path = work_dir / "run_summary.json"
    rpe1_npz_path = work_dir / "rpe1_controls.npz"
    outputs_jsonl_path = work_dir / "runs" / "v2_g2_outputs.jsonl"

    for req_path in (manifest_path, rpe1_npz_path, outputs_jsonl_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Required V2-G2 artifact missing: {req_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    plan_summary = (
        json.loads(plan_summary_path.read_text(encoding="utf-8"))
        if plan_summary_path.is_file()
        else {}
    )
    smoke_results = (
        json.loads(smoke_results_path.read_text(encoding="utf-8"))
        if smoke_results_path.is_file()
        else {}
    )
    run_summary = (
        json.loads(run_summary_path.read_text(encoding="utf-8"))
        if run_summary_path.is_file()
        else {}
    )
    output_records = _load_jsonl(outputs_jsonl_path)

    assets = load_cellgemma_assets_v2(artifacts_dir=artifacts_dir, offline=offline)
    with np.load(rpe1_npz_path, allow_pickle=False) as rpe1_npz_fh:
        rpe1_npz = {k: rpe1_npz_fh[k].copy() for k in rpe1_npz_fh.files}

    print(
        "[V2-G2 analyze] [1/4] Reconstructing Stage 1 + pure-NumPy Stage 2 profiles...",
        flush=True,
    )
    t_rec = time.perf_counter()
    recon = _reconstruct_v2_g2_profiles(
        manifest=manifest,
        output_records=output_records,
        assets=assets,
        rpe1_npz=rpe1_npz,
    )
    rec_elapsed = time.perf_counter() - t_rec
    profiles = recon["profiles"]
    vocabs = recon["vocabs"]

    print(
        "[V2-G2 analyze] [2/4] Evaluating Gate B1 (RPE1 vs K562 + Stage-1 drug probe)...",
        flush=True,
    )
    gate_b1 = _analyze_gate_b1(profiles=profiles, vocabs=vocabs, v2_cache=v2_cache)

    print(
        "[V2-G2 analyze] [3/4] Evaluating Gate B2a (Dual-CRISPRi) & Gate B2b (Dual-Drug)...",
        flush=True,
    )
    gate_b2a = _analyze_gate_b2_modality(
        gate_label="gate_b2a_dual_crispr_k562",
        pair_specs=GATE_B2A_DUAL_CRISPR_PAIRS,
        fwd_profiles=profiles["b2a_dual_crispr_forward"],
        rev_profiles=profiles.get("b2a_dual_crispr_reverse", {}),
        single_profiles=profiles["b1_k562_crispr"],
        gene_vocab=vocabs["k562"],
        key_transform=lambda s: str(s).strip().upper(),
    )
    gate_b2b = _analyze_gate_b2_modality(
        gate_label="gate_b2b_dual_drug_tahoe_0_5_uM",
        pair_specs=GATE_B2B_DUAL_DRUG_PAIRS,
        fwd_profiles=profiles["b2b_dual_drug_forward"],
        rev_profiles=profiles.get("b2b_dual_drug_reverse", {}),
        single_profiles=profiles["c_dose_0_5_uM"],
        gene_vocab=vocabs["tahoe"],
        key_transform=lambda s: str(s).strip().lower(),
    )

    print(
        "[V2-G2 analyze] [4/4] Evaluating Gate C (Dose-Response + Tahoe-100M + Szalai)...",
        flush=True,
    )
    gate_c = _analyze_gate_c(
        profiles=profiles,
        vocabs=vocabs,
        v2_cache=v2_cache,
        indices_root=indices_root,
        offline=offline,
    )

    decisions = evaluate_v2_g2_decisions(
        gate_b1=gate_b1,
        gate_b2a=gate_b2a,
        gate_b2b=gate_b2b,
        gate_c=gate_c,
    )

    def _pkg_ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "not_installed"

    worker_res = run_summary.get("worker_result") or {}
    gpu_telemetry = {
        "gpu": str(run_summary.get("gpu") or smoke_results.get("gpu") or DEFAULT_GPU),
        "gpu_name": str(run_summary.get("gpu_name") or smoke_results.get("gpu_name") or ""),
        "gpu_hourly_usd": float(run_summary.get("gpu_hourly_usd", L40S_HOURLY_USD)),
        "serving_engine": SERVING_ENGINE,
        "vllm_config": worker_res.get("vllm_config") or smoke_results.get("vllm_config"),
        "smoke_n_tasks": int(smoke_results.get("n_smoke_tasks", 6)),
        "smoke_passed": bool(smoke_results.get("smoke_passed", False)),
        "smoke_gpu_seconds": _safe_float(
            run_summary.get("smoke_gpu_seconds", smoke_results.get("smoke_gpu_seconds", 0.0))
        ),
        "smoke_gross_usd": _safe_float(
            run_summary.get("smoke_gross_usd", smoke_results.get("smoke_gross_usd", 0.0))
        ),
        "run_n_completed": int(worker_res.get("completed_this_run", 0)),
        "run_n_errors": int(worker_res.get("errors_this_run", 0)),
        "run_active_gpu_seconds": _safe_float(run_summary.get("run_active_gpu_seconds", 0.0)),
        "run_gross_usd": _safe_float(run_summary.get("run_gross_usd", 0.0)),
        "run_tokens_per_s": _safe_float(worker_res.get("tokens_per_s", 0.0)),
        "run_total_generated_tokens": int(worker_res.get("total_generated_tokens", 0)),
        "combined_gpu_seconds": _safe_float(run_summary.get("combined_gpu_seconds", 0.0)),
        "combined_gross_usd": _safe_float(run_summary.get("combined_gross_usd", 0.0)),
        "max_budget_usd": _safe_float(run_summary.get("max_budget_usd", DEFAULT_MAX_BUDGET_USD)),
        "within_budget": bool(run_summary.get("within_budget", True)),
        "circuit_breaker": worker_res.get("circuit_breaker"),
    }

    rpe1_audit_clean = _sanitize_portable_paths_recursive(
        plan_summary.get("rpe1_control_audit") or {}
    )
    total_elapsed = time.perf_counter() - t_total

    payload: dict[str, Any] = {
        "schema_version": "phenocel_v2_gates_b_c_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "offline_mode": bool(offline),
        "provenance": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "index_version": "v0.1",
            "serving_engine": SERVING_ENGINE,
            "quantization": "bf16",
            "n_repeats": N_REPEATS,
            "max_model_len": MAX_MODEL_LEN,
            "max_new_tokens": MAX_NEW_TOKENS,
            "sampling_params": {
                "do_sample": True,
                "temperature": SAMPLING_TEMPERATURE,
                "top_p": SAMPLING_TOP_P,
                "top_k": SAMPLING_TOP_K,
            },
            "work_dir": _portable_path_str(work_dir),
            "v2_cache_root": _portable_path_str(v2_cache),
            "indices_root": _portable_path_str(indices_root),
            "controls_sample_path": _portable_path_str(assets["controls_path"]),
            "metric_contract_note": (
                "Global absolute-expression Pearson is strictly prohibited and omitted. "
                "All correlations operate exclusively on perturbation deltas (residual_delta, "
                "predicted_lfc, experimental Z-deltas, row-robust-Z tissue differences, Stage 1 "
                "w_bar, and dose fold-changes). No decoders are ever crossed between assays."
            ),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "pyarrow_version": pa.__version__,
            "rdkit_version": _pkg_ver("rdkit"),
            "h5py_version": _pkg_ver("h5py"),
            "platform": platform.platform(),
            "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
        },
        "gpu_telemetry": gpu_telemetry,
        "rpe1_control_audit": rpe1_audit_clean,
        "reconstruction_audit": recon["reconstruction_audit"],
        "gate_b1_non_tumor_rpe1_vs_k562": gate_b1,
        "gate_b2a_dual_crispr_k562": gate_b2a,
        "gate_b2b_dual_drug_tahoe": gate_b2b,
        "gate_c_dose_response": gate_c,
        "decisions": decisions,
        "runtime_seconds": {
            "reconstruction_s": _safe_float(rec_elapsed),
            "gate_b1_s": _safe_float(gate_b1["elapsed_seconds"]),
            "gate_b2a_s": _safe_float(gate_b2a["elapsed_seconds"]),
            "gate_b2b_s": _safe_float(gate_b2b["elapsed_seconds"]),
            "gate_c_s": _safe_float(gate_c["elapsed_seconds"]),
            "total_s": _safe_float(total_elapsed),
        },
    }

    write_json_strict(output_path, payload)
    print(
        f"[V2-G2 analyze] Wrote {_portable_path_str(output_path)} in {total_elapsed:.2f}s | "
        f"B1={decisions['gate_b1_verdict']['verdict']} | "
        f"B1-sec={decisions['gate_b1_secondary_rpe1_drug_stage1_verdict']['verdict']} | "
        f"B2a={decisions['gate_b2a_verdict']['verdict']} | "
        f"B2b={decisions['gate_b2b_verdict']['verdict']} | "
        f"B-overall={decisions['gate_b_overall_verdict']['verdict']} | "
        f"C={decisions['gate_c_verdict']['verdict']}",
        flush=True,
    )
    return payload


# ---------------------------------------------------------------------------
# Modal App, Volumes, and V2G2VLLMWorker (guarded import; modal==1.7.0 safe)
# ---------------------------------------------------------------------------

try:
    import modal as _modal
except ImportError:
    _modal = None

modal: Any = _modal

if modal is not None:
    _HF_CONTAINER_ENV: dict[str, str] = {
        "HF_HOME": HF_CACHE_MOUNT_PATH,
        "HF_HUB_CACHE": f"{HF_CACHE_MOUNT_PATH}/hub",
        "HF_XET_CACHE": f"{HF_CACHE_MOUNT_PATH}/xet",
    }

    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    staging_vol = modal.Volume.from_name(STAGING_VOLUME_NAME, create_if_missing=True)

    # Top-level coordinator App: zero heavy GPU images attached.
    app = modal.App("phenocel-v2-gates-gpu")
    # Isolated GPU worker App pinned to exact Gate 1/S2B verified vLLM stack (cached layer hit).
    gpu_app = modal.App("phenocel-v2-gates-vllm")

    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm==0.34.0",
            "transformers==5.22.2",
            "huggingface-hub==2.5.0",
        )
        .env(_HF_CONTAINER_ENV)
    )

    @gpu_app.cls(
        image=vllm_image,
        gpu=DEFAULT_GPU,
        max_containers=1,
        timeout=3600,
        startup_timeout=900,
        scaledown_window=60,
        retries=modal.Retries(max_retries=0),
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    class V2G2VLLMWorker:
        """Warm single-container ``vllm==0.34.0`` worker for V2-G2 (Gates B + C).

        NOTE: ``modal==1.7.0`` ``modal.parameter()`` ONLY supports
        ``int, str, bytes, bool`` (no ``float``, no stringified annotations).
        """

        max_model_len: int = modal.parameter(default=MAX_MODEL_LEN)
        max_num_seqs: int = modal.parameter(default=128)
        gpu_memory_utilization_str: str = modal.parameter(default="0.92")
        enable_prefix_caching: int = modal.parameter(default=1)

        @modal.enter()
        def load_model(self) -> None:
            import torch
            import transformers
            import vllm
            from transformers import AutoTokenizer
            from vllm import LLM

            model_dir = Path(MODEL_LOCAL_DIR)
            if not (model_dir / "config.json").exists():
                raise RuntimeError(
                    f"Model weights not found at {MODEL_LOCAL_DIR}. "
                    "Ensure phenocel-hf-cache volume is populated."
                )

            self.gpu_name = _query_gpu_name_no_cuda_init()
            self.gpu_memory_utilization = float(self.gpu_memory_utilization_str)
            self.prefix_caching_enabled = bool(self.enable_prefix_caching)
            self.package_versions = {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "vllm": str(vllm.__version__),
            }
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True
            )
            self.enforce_eager_used = False
            self.cuda_graph_fallback_reason: str | None = None

            llm_kwargs: dict[str, Any] = {
                "model": str(model_dir),
                "dtype": "bfloat16",
                "trust_remote_code": False,
                "max_model_len": int(self.max_model_len),
                "max_num_seqs": int(self.max_num_seqs),
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "enable_prefix_caching": self.prefix_caching_enabled,
            }
            t0 = time.perf_counter()
            try:
                self.llm = LLM(enforce_eager=False, **llm_kwargs)
            except Exception as graph_exc:
                self.cuda_graph_fallback_reason = f"{type(graph_exc).__name__}: {graph_exc}"
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                self.enforce_eager_used = True
                t0 = time.perf_counter()
                self.llm = LLM(enforce_eager=True, **llm_kwargs)

            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
            self.model_load_time_s = float(time.perf_counter() - t0)

        def _make_generate_batch_fn(
            self,
            stop_token_ids: list[int],
        ) -> Callable[
            [Sequence[Mapping[str, Any]], Sequence[Sequence[int]]],
            list[tuple[str, int, str]],
        ]:
            import torch
            from vllm import SamplingParams

            def _maybe_sync() -> None:
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()

            def _gen(
                chunk_tasks: Sequence[Mapping[str, Any]],
                chunk_ids: Sequence[Sequence[int]],
            ) -> list[tuple[str, int, str]]:
                prompts = [{"prompt_token_ids": list(ids)} for ids in chunk_ids]
                sp_list = [
                    SamplingParams(
                        temperature=SAMPLING_TEMPERATURE,
                        top_p=SAMPLING_TOP_P,
                        top_k=SAMPLING_TOP_K,
                        max_tokens=int(t.get("max_new_tokens", MAX_NEW_TOKENS)),
                        stop_token_ids=stop_token_ids,
                        seed=int(t["seed"]),
                        skip_special_tokens=True,
                    )
                    for t in chunk_tasks
                ]
                _maybe_sync()
                req_outputs = self.llm.generate(prompts, sp_list)
                _maybe_sync()
                results: list[tuple[str, int, str]] = []
                for req_out in req_outputs:
                    out0 = req_out.outputs[0]
                    results.append(
                        (
                            str(out0.text or "").strip(),
                            int(len(out0.token_ids)),
                            _normalize_finish_reason(out0.finish_reason),
                        )
                    )
                return results

            return _gen

        @modal.method()
        def run_smoke(self) -> dict[str, Any]:
            """Execute the 6-task modality smoke test and commit outputs to staging volume."""
            t_method0 = time.perf_counter()
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_V2G2_PREFIX
            templates = json.loads(
                (staging_root / "manifests" / "templates.json").read_text(encoding="utf-8")
            )
            smoke_manifest = json.loads(
                (staging_root / "manifests" / "smoke_tasks.json").read_text(encoding="utf-8")
            )
            tasks = list(smoke_manifest["tasks"])
            all_input_ids, tok_info = _pretokenize_tasks(
                tasks, templates, self.tokenizer, max_model_len=int(self.max_model_len)
            )

            out_path = staging_root / "smoke" / "smoke_outputs.jsonl"
            skip_path = staging_root / "smoke" / "smoke_skipped.jsonl"

            res = execute_tasks_with_engine(
                tasks,
                input_ids_by_task=all_input_ids,
                output_jsonl=out_path,
                skipped_jsonl=skip_path,
                generate_batch_fn=self._make_generate_batch_fn(list(tok_info["stop_token_ids"])),
                gpu_name=self.gpu_name,
                checkpoint_tasks=len(tasks),
                resume=False,
                commit_fn=staging_vol.commit,
                reload_fn=staging_vol.reload,
                circuit_breaker_min_tasks=10000,  # Smoke performs strict per-task CPU audit.
            )
            method_wall_s = float(time.perf_counter() - t_method0)

            return dict(
                sanitize_json_payload(
                    {
                        "status": "ok",
                        "gpu_name": str(self.gpu_name),
                        "model_load_time_s": float(self.model_load_time_s),
                        "method_wall_time_s": method_wall_s,
                        "max_prompt_tokens": int(tok_info["max_prompt_tokens"]),
                        "min_prompt_tokens": int(tok_info["min_prompt_tokens"]),
                        "stop_token_ids": list(tok_info["stop_token_ids"]),
                        "enforce_eager": bool(self.enforce_eager_used),
                        "cuda_graph_fallback_reason": self.cuda_graph_fallback_reason,
                        "package_versions": self.package_versions,
                        "vllm_config": {
                            "max_model_len": int(self.max_model_len),
                            "max_num_seqs": int(self.max_num_seqs),
                            "gpu_memory_utilization_str": str(self.gpu_memory_utilization_str),
                            "enable_prefix_caching": int(self.enable_prefix_caching),
                        },
                        **res,
                    }
                )
            )

        @modal.method()
        def run_full_manifest(
            self,
            *,
            checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
            resume: bool = True,
            max_run_gpu_seconds_int: int = 0,
        ) -> dict[str, Any]:
            """Execute all 699 tasks in one warm L40S container with <=100-task checkpoints."""
            t_method0 = time.perf_counter()
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_V2G2_PREFIX
            templates = json.loads(
                (staging_root / "manifests" / "templates.json").read_text(encoding="utf-8")
            )
            manifest = json.loads(
                (staging_root / "manifests" / "manifest.json").read_text(encoding="utf-8")
            )
            tasks = sorted(
                list(manifest["tasks"]),
                key=lambda t: (
                    str(t.get("template_group") or t["template_key"]),
                    str(t["task_id"]),
                ),
            )
            all_input_ids, tok_info = _pretokenize_tasks(
                tasks, templates, self.tokenizer, max_model_len=int(self.max_model_len)
            )

            out_path = staging_root / "runs" / "v2_g2_outputs.jsonl"
            skip_path = staging_root / "runs" / "v2_g2_skipped.jsonl"

            res = execute_tasks_with_engine(
                tasks,
                input_ids_by_task=all_input_ids,
                output_jsonl=out_path,
                skipped_jsonl=skip_path,
                generate_batch_fn=self._make_generate_batch_fn(list(tok_info["stop_token_ids"])),
                gpu_name=self.gpu_name,
                checkpoint_tasks=min(int(checkpoint_tasks), DEFAULT_CHECKPOINT_TASKS),
                resume=bool(resume),
                commit_fn=staging_vol.commit,
                reload_fn=staging_vol.reload,
                max_run_gpu_seconds=(
                    float(max_run_gpu_seconds_int) if int(max_run_gpu_seconds_int) > 0 else None
                ),
                base_gpu_seconds=float(self.model_load_time_s),
            )
            method_wall_s = float(time.perf_counter() - t_method0)

            return dict(
                sanitize_json_payload(
                    {
                        "status": "ok",
                        "gpu_name": str(self.gpu_name),
                        "model_load_time_s": float(self.model_load_time_s),
                        "method_wall_time_s": method_wall_s,
                        "active_gpu_seconds": float(self.model_load_time_s + method_wall_s),
                        "max_prompt_tokens": int(tok_info["max_prompt_tokens"]),
                        "min_prompt_tokens": int(tok_info["min_prompt_tokens"]),
                        "stop_token_ids": list(tok_info["stop_token_ids"]),
                        "enforce_eager": bool(self.enforce_eager_used),
                        "cuda_graph_fallback_reason": self.cuda_graph_fallback_reason,
                        "package_versions": self.package_versions,
                        "vllm_config": {
                            "max_model_len": int(self.max_model_len),
                            "max_num_seqs": int(self.max_num_seqs),
                            "gpu_memory_utilization_str": str(self.gpu_memory_utilization_str),
                            "enable_prefix_caching": int(self.enable_prefix_caching),
                            "checkpoint_tasks": min(
                                int(checkpoint_tasks), DEFAULT_CHECKPOINT_TASKS
                            ),
                        },
                        **res,
                    }
                )
            )

    def _upload_manifests_to_staging(work_dir: Path) -> None:
        manifests_dir = work_dir / "manifests"
        required = ("templates.json", "manifest.json", "smoke_tasks.json")
        for fname in required:
            if not (manifests_dir / fname).is_file():
                raise FileNotFoundError(
                    f"Missing {manifests_dir / fname}. Run `--stage plan` first."
                )
        files_to_upload = [p for p in manifests_dir.glob("*.json") if p.is_file()]
        with staging_vol.batch_upload(force=True) as batch:
            for local_file in files_to_upload:
                remote = f"/{STAGING_V2G2_PREFIX}/manifests/{local_file.name}"
                batch.put_file(str(local_file), remote)
        print(
            f"[V2-G2 staging] Uploaded {len(files_to_upload)} manifest files to "
            f"{STAGING_VOLUME_NAME}:/{STAGING_V2G2_PREFIX}/manifests/"
        )

    def _download_staging_file(remote_relpath: str, local_dest: Path) -> bool:
        try:
            chunks = list(staging_vol.read_file(remote_relpath))
        except FileNotFoundError:
            return False
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        local_dest.write_bytes(b"".join(chunks))
        return True

    def _download_run_outputs(work_dir: Path) -> dict[str, bool]:
        downloaded: dict[str, bool] = {}
        for fname in ("v2_g2_outputs.jsonl", "v2_g2_skipped.jsonl"):
            ok = _download_staging_file(
                f"{STAGING_V2G2_PREFIX}/runs/{fname}",
                work_dir / "runs" / fname,
            )
            downloaded[fname] = ok
            print(f"[V2-G2 download] {fname} -> {'OK' if ok else 'ABSENT'}")
        return downloaded

    @app.local_entrypoint()
    def main(
        stage: str = "plan",
        max_budget_usd: str = "2.50",
        gpu: str = DEFAULT_GPU,
        resume: bool = True,
        offline: bool = False,
        checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
        max_num_seqs: int = 128,
        gpu_memory_utilization: str = "0.92",
        enable_prefix_caching: int = 1,
        work_dir: str = str(DEFAULT_WORK_DIR),
        v2_cache: str = str(DEFAULT_V2_CACHE),
        catalog_dir: str = str(DEFAULT_CATALOG_DIR),
        indices_root: str = str(DEFAULT_INDICES_ROOT),
        output: str = str(DEFAULT_OUTPUT),
        artifacts_dir: str = "",
    ) -> None:
        """Modal CLI entrypoint for V2-G2 stages: ``plan | smoke | run | download | analyze``."""
        norm_stage = stage.strip().lower().replace("-", "_")
        if norm_stage not in SUPPORTED_STAGES:
            raise ValueError(f"Unsupported --stage {stage!r}; expected one of {SUPPORTED_STAGES}")

        w_dir = Path(work_dir)
        v2_c = Path(v2_cache)
        c_dir = Path(catalog_dir)
        i_root = Path(indices_root)
        a_dir = Path(artifacts_dir) if artifacts_dir.strip() else None
        cap_usd = float(max_budget_usd)

        if norm_stage == "plan":
            summary = plan_v2_gpu_gates(
                work_dir=w_dir,
                v2_cache=v2_c,
                catalog_dir=c_dir,
                indices_root=i_root,
                artifacts_dir=a_dir,
                offline=bool(offline),
            )
            print(
                f"[V2-G2 plan] tasks={summary['n_tasks_total']}, "
                f"smoke={summary['n_smoke_tasks']}, "
                f"sha256_all_passed={summary['sha256_parity_audit']['all_passed']}, "
                f"rpe1_mapped_genes={summary['rpe1_control_audit']['n_unique_mapped_genes']}"
            )
            return

        if norm_stage == "smoke":
            manifests_dir = w_dir / "manifests"
            if not (manifests_dir / "smoke_tasks.json").is_file():
                raise FileNotFoundError(
                    f"Missing {manifests_dir / 'smoke_tasks.json'}. Run `--stage plan` first."
                )
            _upload_manifests_to_staging(w_dir)
            print(
                f"[V2-G2 smoke] Launching 6-task modality smoke test on {gpu} "
                f"(vllm==0.34.0, max_model_len={MAX_MODEL_LEN}, max_num_seqs={max_num_seqs}, "
                f"mem={gpu_memory_utilization}, prefix={bool(enable_prefix_caching)})..."
            )
            with gpu_app.run():
                worker_cls = V2G2VLLMWorker.with_options(
                    gpu=gpu,
                    max_containers=1,
                    timeout=3600,
                    scaledown_window=60,
                    retries=modal.Retries(max_retries=0),
                )
                worker = worker_cls(
                    max_model_len=MAX_MODEL_LEN,
                    max_num_seqs=int(max_num_seqs),
                    gpu_memory_utilization_str=str(gpu_memory_utilization),
                    enable_prefix_caching=int(enable_prefix_caching),
                )
                worker_res = worker.run_smoke.remote()

            smoke_jsonl_local = w_dir / "smoke" / "smoke_outputs.jsonl"
            _download_staging_file(
                f"{STAGING_V2G2_PREFIX}/smoke/smoke_outputs.jsonl",
                smoke_jsonl_local,
            )
            _download_staging_file(
                f"{STAGING_V2G2_PREFIX}/smoke/smoke_skipped.jsonl",
                w_dir / "smoke" / "smoke_skipped.jsonl",
            )

            templates = json.loads((manifests_dir / "templates.json").read_text(encoding="utf-8"))
            smoke_manifest = json.loads(
                (manifests_dir / "smoke_tasks.json").read_text(encoding="utf-8")
            )
            full_manifest = json.loads(
                (manifests_dir / "manifest.json").read_text(encoding="utf-8")
            )
            smoke_records = _load_jsonl(smoke_jsonl_local)

            smoke_results = evaluate_smoke_outputs(
                smoke_tasks=smoke_manifest["tasks"],
                smoke_records=smoke_records,
                templates=templates,
                worker_metrics=worker_res,
                n_run_tasks=int(full_manifest["n_tasks"]),
                checkpoint_tasks=int(checkpoint_tasks),
                max_num_seqs=int(max_num_seqs),
                gpu=gpu,
                max_budget_usd=cap_usd,
            )
            smoke_results_path = w_dir / "smoke_results.json"
            smoke_results_path.write_text(
                json.dumps(smoke_results, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            cp = smoke_results["cost_projection"]
            print(
                f"[V2-G2 smoke] Saved {smoke_results_path} | "
                f"smoke_passed={smoke_results['smoke_passed']} | "
                f"max_prompt_tok={smoke_results['max_prompt_tokens']} | "
                f"smoke_tok/s={smoke_results['smoke_tokens_per_s']:.1f} | "
                f"smoke_usd=${smoke_results['smoke_gross_usd']:.4f} | "
                f"proj_total_1.35x=${cp['projected_total_usd_with_margin']:.3f} <= ${cap_usd:.2f}"
            )
            if not smoke_results["smoke_passed"]:
                print(
                    f"[V2-G2 smoke] FAILURES: {smoke_results['gate_failures']}",
                    file=sys.stderr,
                )
                raise SystemExit(1)
            return

        if norm_stage == "run":
            smoke_results_path = w_dir / "smoke_results.json"
            if not smoke_results_path.is_file():
                raise FileNotFoundError(
                    f"Pre-flight abort: missing {smoke_results_path}. Run `--stage smoke` first."
                )
            smoke_data = json.loads(smoke_results_path.read_text(encoding="utf-8"))
            pf = validate_preflight_smoke_and_budget(smoke_data, cap_usd, gpu=gpu)
            smoke_usd = float(pf["smoke_usd"])
            proj_run_usd = float(pf["proj_run_usd"])
            proj_total_usd = float(pf["proj_total_usd"])
            hourly_usd = float(pf["hourly_usd"])
            max_run_gpu_sec = int(pf["max_run_gpu_sec"])

            print(
                f"[V2-G2 run] Pre-flight PASS: smoke=${smoke_usd:.4f} + "
                f"proj_run=${proj_run_usd:.4f} = ${proj_total_usd:.4f} <= ${cap_usd:.2f} "
                f"(hard mid-run GPU cap={max_run_gpu_sec}s)"
            )
            _upload_manifests_to_staging(w_dir)

            with gpu_app.run():
                worker_cls = V2G2VLLMWorker.with_options(
                    gpu=gpu,
                    max_containers=1,
                    timeout=3600,
                    scaledown_window=60,
                    retries=modal.Retries(max_retries=0),
                )
                worker = worker_cls(
                    max_model_len=MAX_MODEL_LEN,
                    max_num_seqs=int(max_num_seqs),
                    gpu_memory_utilization_str=str(gpu_memory_utilization),
                    enable_prefix_caching=int(enable_prefix_caching),
                )
                run_res = worker.run_full_manifest.remote(
                    checkpoint_tasks=min(int(checkpoint_tasks), DEFAULT_CHECKPOINT_TASKS),
                    resume=bool(resume),
                    max_run_gpu_seconds_int=max_run_gpu_sec,
                )

            downloaded = _download_run_outputs(w_dir)
            run_gpu_seconds = float(run_res.get("active_gpu_seconds", 0.0))
            run_gross_usd = (run_gpu_seconds / 3600.0) * hourly_usd
            combined_gpu_seconds = float(smoke_data.get("smoke_gpu_seconds", 0.0)) + run_gpu_seconds
            combined_gross_usd = smoke_usd + run_gross_usd

            outputs_local = w_dir / "runs" / "v2_g2_outputs.jsonl"
            all_completed_keys = load_completed_task_keys(outputs_local)

            run_summary = sanitize_json_payload(
                {
                    "schema_version": "phenocel_v2_g2_run_summary_v1",
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "serving_engine": SERVING_ENGINE,
                    "gpu": gpu,
                    "gpu_name": str(run_res.get("gpu_name") or gpu),
                    "gpu_hourly_usd": hourly_usd,
                    "max_budget_usd": cap_usd,
                    "resume": bool(resume),
                    "downloaded_files": downloaded,
                    "total_unique_completed_local": len(all_completed_keys),
                    "run_active_gpu_seconds": run_gpu_seconds,
                    "run_gross_usd": float(run_gross_usd),
                    "smoke_gpu_seconds": float(smoke_data.get("smoke_gpu_seconds", 0.0)),
                    "smoke_gross_usd": float(smoke_usd),
                    "combined_gpu_seconds": float(combined_gpu_seconds),
                    "combined_gross_usd": float(combined_gross_usd),
                    "within_budget": bool(combined_gross_usd <= cap_usd),
                    "worker_result": run_res,
                }
            )
            run_summary_path = w_dir / "run_summary.json"
            run_summary_path.write_text(
                json.dumps(run_summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"[V2-G2 run] Saved {run_summary_path} | "
                f"completed_this_run={run_res['completed_this_run']}, "
                f"resumed={run_res['skipped_resumed']}, "
                f"errors={run_res['errors_this_run']}, "
                f"unique_local={len(all_completed_keys)}/699 | "
                f"tok/s={run_res['tokens_per_s']:.1f} | "
                f"run_gpu={run_gpu_seconds:.1f}s (${run_gross_usd:.4f}) | "
                f"combined=${combined_gross_usd:.4f} <= ${cap_usd:.2f}"
            )
            return

        if norm_stage == "download":
            _download_run_outputs(w_dir)
            return

        if norm_stage == "analyze":
            analyze_v2_gpu_gates(
                work_dir=w_dir,
                v2_cache=v2_c,
                indices_root=i_root,
                output_path=Path(output),
                artifacts_dir=a_dir,
                offline=bool(offline),
            )
            return


# ---------------------------------------------------------------------------
# Pure-CPU CLI Entrypoint (Zero-Modal, Zero-PyTorch)
# ---------------------------------------------------------------------------


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PhenoCel V2-G2 (Gates B + C) planner & Modal GPU runner."
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=list(SUPPORTED_STAGES),
        help="Stage to run ('plan' or 'analyze' locally; 'smoke'/'run'/'download' via modal run).",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--v2-cache", type=Path, default=DEFAULT_V2_CACHE)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--indices-root", type=Path, default=DEFAULT_INDICES_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(list(argv) if argv is not None else None)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CPU stages cleanly without requiring Modal or PyTorch."""
    args = parse_cli_args(argv)
    stage = args.stage.strip().lower()

    if stage in {"smoke", "run", "download"}:
        print(
            f"Stage {stage!r} requires Modal. Invoke via "
            "`uv run --no-sync --with 'modal>=0.64' modal run "
            f"scripts/run_v2_gates_gpu.py --stage {stage}`.",
            file=sys.stderr,
        )
        return 2

    if stage == "plan":
        summary = plan_v2_gpu_gates(
            work_dir=args.work_dir,
            v2_cache=args.v2_cache,
            catalog_dir=args.catalog_dir,
            indices_root=args.indices_root,
            artifacts_dir=args.artifacts_dir,
            offline=bool(args.offline),
        )
        print(
            f"[V2-G2 plan] tasks={summary['n_tasks_total']}, "
            f"smoke={summary['n_smoke_tasks']}, "
            f"sha256_all_passed={summary['sha256_parity_audit']['all_passed']}, "
            f"rpe1_mapped_genes={summary['rpe1_control_audit']['n_unique_mapped_genes']}, "
            f"clean_mean_spearman={summary['rpe1_control_audit']['raw_core_control_mean_vs_clean_mean_spearman']:.6f}"
        )
        return 0

    if stage == "analyze":
        analyze_v2_gpu_gates(
            work_dir=args.work_dir,
            v2_cache=args.v2_cache,
            indices_root=args.indices_root,
            output_path=args.output,
            artifacts_dir=args.artifacts_dir,
            offline=bool(args.offline),
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
