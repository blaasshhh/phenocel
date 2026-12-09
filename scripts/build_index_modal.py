"""Distributed Modal GPU batch indexer and CPU artifact builder for PhenoCel v0.1.

Orchestrates the end-to-end offline pipeline for ``tahoe_solid`` (2,763 drugs)
and ``k562_aligned`` (2,763 drugs + 428 CRISPRi = 3,191 perturbations):

1. ``--stage plan`` (CPU): builds compact cell templates, 24 perturbation-level
   shards (11 ``tahoe_solid`` + 13 ``k562_aligned``), and the 20-perturbation
   (100-task) stratified micro-pilot manifest (< 5 MB total), verifying 100%
   K562 ``Source:`` ordinal invariance and bit-exact SHA-256 prompt parity.
2. ``--stage pilot`` (Modal GPU): benchmarks 4 ``vllm==0.34.0`` throughput
   configs on ``NVIDIA L40S`` (``max_model_len=12288``), enforces strict CPU
   fidelity gates against ``baseline_c32``, selects the fastest passing config,
   and projects exact GPU-hours and gross/net USD cost.
3. ``--stage generate`` (Modal GPU): runs ``VLLMBatchWorker`` across 24 shards
   (default ``--max-workers 8``) reading cached ``google/cellgemma-e4b`` weights
   from ``phenocel-hf-cache`` with per-shard isolated JSONL outputs,
   ``resume=True``, ``<= 50``-perturbation commits, single-task fallback, and
   an automatic ``> 1%`` error / malformed-token circuit breaker.
4. ``--stage download`` (Modal Volume -> CPU): fetches shard JSONLs locally.
5. ``--stage build-cpu`` (CPU): deduplicates Stage 1 tokens left-to-right across
   both signs, runs pure-NumPy Stage 2 ``NumPyExpressionDecoder`` on native
   vocabularies before projecting ``k562_aligned`` to ``shared_18127``, writes
   ``stage1_ranks.npz``, ``stage2_lfc.npy`` (``float16``), 25-column ZSTD
   ``metadata.parquet``, and ``manifest.json``, then runs
   ``build_null_distributions_for_context``.
6. ``--stage verify`` (CPU, Zero-psutil): cold-loads indices via ``mmap``,
   verifies ``< 2.0 s`` load time, ``<= 150 MB`` RAM (exact buffer sum + stdlib
   OS RSS), SHA-256 digests, ``0 NaN/Inf``, 1:1 ``MatchResult`` schema
   compatibility, and 100% positive controls.
7. ``--stage publish`` (CPU, explicit opt-in): generates an Apache 2.0 Hugging
   Face Dataset Card, uploads versioned artifacts, tags ``v0.1``, and verifies
   clean temporary-directory download SHA-256 parity.

Strict module invariants:
- NO ``from __future__ import annotations`` (Modal 1.7.0 ``modal.parameter()``
  requires evaluated runtime annotations, and only supports ``int, str, bytes,
  bool`` — never ``float``).
- ZERO unconditional imports of ``torch``, ``transformers``, ``modal``,
  ``rdkit``, ``pandas``, or ``psutil``.
- ``phenocel.*``, ``pyarrow``, ``scipy``, and ``huggingface_hub`` are lazily
  imported inside CPU functions so minimal remote Modal GPU containers import
  this module cleanly.
"""

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import numpy as np

# ---------------------------------------------------------------------------
# Pinned model, empirical gate, and Modal infrastructure constants
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"
INDEX_VERSION: Final[str] = "v0.1"
SERVING_ENGINE: Final[str] = "vllm==0.34.0"

TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0

MAX_MODEL_LEN: Final[int] = 12288
MAX_NEW_TOKENS: Final[int] = 4096
SAMPLING_TEMPERATURE: Final[float] = 0.7
SAMPLING_TOP_P: Final[float] = 0.95
SAMPLING_TOP_K: Final[int] = 64
N_REPEATS: Final[int] = 5
CONCENTRATION_UM: Final[float] = 0.5

DEFAULT_TAHOE_SHARDS: Final[int] = 11
DEFAULT_K562_SHARDS: Final[int] = 13
DEFAULT_MAX_WORKERS: Final[int] = 8
DEFAULT_CHECKPOINT_PERTS: Final[int] = 50
DEFAULT_CELL_STRATEGY: Final[str] = "head"
DEFAULT_GPU: Final[str] = "L40S"

MAX_MANIFEST_BYTES: Final[int] = 5 * 1024 * 1024  # 5 MiB strict upper bound

CIRCUIT_BREAKER_MIN_TASKS: Final[int] = 50
CIRCUIT_BREAKER_HEAD_TOKENS: Final[int] = 500
CIRCUIT_BREAKER_MAX_ERROR_RATE: Final[float] = 0.01
CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE: Final[float] = 0.01
CIRCUIT_BREAKER_MAX_MALFORMED_RATE: Final[float] = 0.08

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
STAGING_VOLUME_NAME: Final[str] = "phenocel-index-staging"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"
STAGING_MOUNT_PATH: Final[str] = "/staging"
STAGING_S2B_PREFIX: Final[str] = "s2b/v0.1"

DEFAULT_CATALOG_DIR: Final[Path] = Path(".cache/catalogs/v0.1")
DEFAULT_WORK_DIR: Final[Path] = Path(".cache/s2b/v0.1")
DEFAULT_INDICES_ROOT: Final[Path] = Path(".cache/indices/v0.1")
DEFAULT_VERIFY_SUMMARY: Final[Path] = Path("benchmarks/s2b_index_build_summary.json")

GPU_HOURLY_USD: Final[dict[str, float]] = {
    "L40S": 1.95,
    "A100": 2.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}
STARTER_CREDIT_USD: Final[float] = 30.0
S1B_FALLBACK_MEAN_TOKENS_4096: Final[dict[str, float]] = {
    "tahoe_native": 2553.0,
    "tahoe_renorm": 3481.2,
    "k562_crispr": 2885.5,
}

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

_SIGNED_GENE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[+-][A-Z0-9][A-Za-z0-9._-]*$")

# 4 resilient micro-pilot vLLM configurations evaluated on L40S (max_model_len=12288).
PILOT_CONFIGS: Final[tuple[dict[str, Any], ...]] = (
    {
        "name": "baseline_c32",
        "max_model_len": MAX_MODEL_LEN,
        "max_num_seqs": 32,
        "gpu_memory_utilization_str": "0.90",
        "enable_prefix_caching": 0,
        "chunk_tasks": 32,
    },
    {
        "name": "opt_s128_noprefix",
        "max_model_len": MAX_MODEL_LEN,
        "max_num_seqs": 128,
        "gpu_memory_utilization_str": "0.92",
        "enable_prefix_caching": 0,
        "chunk_tasks": 100,
    },
    {
        "name": "opt_s192_noprefix",
        "max_model_len": MAX_MODEL_LEN,
        "max_num_seqs": 192,
        "gpu_memory_utilization_str": "0.92",
        "enable_prefix_caching": 0,
        "chunk_tasks": 100,
    },
    {
        "name": "opt_s128_prefix",
        "max_model_len": MAX_MODEL_LEN,
        "max_num_seqs": 128,
        "gpu_memory_utilization_str": "0.92",
        "enable_prefix_caching": 1,
        "chunk_tasks": 100,
    },
)

# Micro-pilot fixed anchors (10 tahoe_solid + 6 k562_aligned + 4 k562_crispr = 20 perts).
PILOT_TAHOE_ANCHOR_DRUGS: Final[tuple[str, ...]] = (
    "imatinib",
    "vorinostat",
    "everolimus",
    "erlotinib",
    "bortezomib",
)
PILOT_K562_ANCHOR_DRUGS: Final[tuple[str, ...]] = (
    "imatinib",
    "vorinostat",
    "everolimus",
    "dasatinib",
    "bortezomib",
    "erlotinib",
)
PILOT_K562_CRISPR_GENES: Final[tuple[str, ...]] = ("ABL1", "BCR", "HDAC1", "MTOR")

# Positive controls verified in --stage verify (mirrors scripts/curate_catalogs.py).
BENCHMARK2_K562_DRUGS: Final[dict[str, str]] = {
    "Imatinib": "imatinib",
    "Dasatinib": "dasatinib",
    "Nilotinib": "nilotinib",
    "Vorinostat": "vorinostat",
    "Panobinostat": "panobinostat",
    "Everolimus": "everolimus",
    "Sirolimus": "sirolimus",
    "JQ1": "jq1-(+)",
    "Birabresib": "otx015",
    "Tanespimycin": "tanespimycin",
    "Luminespib": "nvp-auy922",
    "Bortezomib": "bortezomib",
    "Carfilzomib": "carfilzomib",
    "Etoposide": "etoposide",
    "Doxorubicin": "doxorubicin",
    "Barasertib": "barasertib",
    "Methotrexate": "methotrexate",
    "Gemcitabine": "gemcitabine",
    "Hydroxyurea": "hydroxyurea",
    "Selinexor": "selinexor",
}
TAHOE_EGFR_SMOKE_DRUGS: Final[dict[str, str]] = {
    "Osimertinib": "osimertinib",
    "Gefitinib": "gefitinib",
    "Erlotinib": "erlotinib",
}
S1B_PILOT_DRUGS: Final[dict[str, str]] = {
    "Imatinib": "imatinib",
    "Vorinostat": "vorinostat",
    "Everolimus": "everolimus",
    "Erlotinib": "erlotinib",
    "Vemurafenib": "vemurafenib",
    "Trametinib": "trametinib",
    "Palbociclib": "palbociclib",
    "Ruxolitinib": "ruxolitinib",
    "Dexamethasone": "dexamethasone",
    "Metformin": "metformin",
    "Atorvastatin": "atorvastatin",
    "Celecoxib": "celecoxib",
    "Tamoxifen": "tamoxifen",
    "Ciprofloxacin": "ciprofloxacin",
    "Losartan": "losartan",
}
BENCHMARK2_K562_CRISPR_GENES: Final[tuple[str, ...]] = (
    "BCR",
    "ABL1",
    "HDAC1",
    "HDAC2",
    "MTOR",
    "MYC",
    "HSP90AA1",
    "PSMB5",
    "TOP2A",
    "AURKB",
    "DHFR",
    "RRM1",
    "RRM2",
    "XPO1",
)

SUPPORTED_STAGES: Final[tuple[str, ...]] = (
    "plan",
    "pilot",
    "generate",
    "download",
    "build-cpu",
    "verify",
    "publish",
)


class BatchQualityAbortError(RuntimeError):
    """Raised when shard error or malformed-token rate breaches the 1% circuit breaker."""


# ---------------------------------------------------------------------------
# Pure-Python helpers (container-safe: stdlib + numpy only)
# ---------------------------------------------------------------------------


def sanitize_json_payload(payload: Any) -> Any:
    """Round-trip remote Modal return payloads through JSON to strip TorchVersion/custom types."""
    return json.loads(json.dumps(payload, allow_nan=False))


def compute_task_seed(context_id: str, perturbation_id: str, repeat_idx: int) -> int:
    """Return deterministic 31-bit seed from ``(context_id, perturbation_id, repeat_idx)``."""
    digest = hashlib.sha256(
        f"{context_id}|{perturbation_id}|{int(repeat_idx)}".encode()
    ).hexdigest()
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


def get_template_gene_vocabs(templates: Mapping[str, Any]) -> dict[str, list[str]]:
    """Extract normalized ``tahoe``, ``k562``, and ``shared_18127`` lists from ``templates``."""
    raw = templates["gene_vocabs"]

    def _as_list(entry: Any) -> list[str]:
        if isinstance(entry, str):
            return entry.split()
        return [str(g).strip().upper() for g in entry]

    tahoe = _as_list(raw["tahoe"])
    k562 = _as_list(raw["k562"])
    if "shared_18127" in raw:
        shared = _as_list(raw["shared_18127"])
    else:
        tahoe_set = set(tahoe)
        shared = [g for g in k562 if g in tahoe_set]
    return {"tahoe": tahoe, "k562": k562, "shared_18127": shared}


def reconstruct_turn_prompt(
    task: Mapping[str, Any],
    templates: Mapping[str, Any],
    *,
    verify_sha256: bool = True,
) -> str:
    """Reconstruct exact Gemma 4 turn prompt from a compact task spec and ``templates.json``.

    Strictly enforces the non-conversational ``google/cellgemma-e4b`` wrapper and
    asserts bit-exact ``prompt_sha256`` equality before tokenization when
    ``verify_sha256=True``.
    """
    modality = str(task["modality"])
    if modality == "small_molecule":
        drug_name = str(task.get("drug_name") or task.get("name") or "").strip()
        smiles = str(task.get("smiles") or "").strip()
        conc = task.get("concentration_um")
        if not drug_name or not smiles or conc is None:
            raise ValueError(
                f"small_molecule task {task.get('task_id')!r} missing "
                "drug_name/smiles/concentration_um"
            )
        perturbation_text = (
            f"Drug name: {drug_name}\n"
            f"Drug SMILES: {smiles}\n"
            f"Concentration: {format_concentration_um_pure(float(conc))}"
        )
    elif modality == "crispr_knockdown":
        gene_symbol = str(task.get("gene_symbol") or task.get("name") or "").strip().upper()
        if not gene_symbol:
            raise ValueError(f"crispr_knockdown task {task.get('task_id')!r} missing gene_symbol")
        kg_map = templates["kg_sentences"]
        if gene_symbol not in kg_map:
            raise KeyError(f"Missing kg_sentences entry for CRISPRi gene {gene_symbol!r}")
        sentence = str(kg_map[gene_symbol]).strip()
        if not sentence or sentence.upper() == gene_symbol:
            raise ValueError(
                f"Invalid kg_sentences entry for {gene_symbol!r}: must be descriptive text, "
                "never blank or a bare gene symbol"
            )
        perturbation_text = f"Gene knockdown: {sentence}"
    else:
        raise ValueError(f"Unsupported task modality {modality!r}")

    template_key = str(task["template_key"])
    cell_templates = templates["cell_templates"]
    if template_key not in cell_templates:
        raise KeyError(f"Missing cell template {template_key!r} in templates.json")
    tpl = cell_templates[template_key]
    preamble = str(templates["preamble"])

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
                f"Reconstructed prompt body for {task.get('task_id')!r} contains forbidden "
                f"control token {forbidden!r}"
            )
    prompt = f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n"

    if verify_sha256:
        expected_sha = str(task.get("prompt_sha256") or "")
        actual_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Prompt SHA-256 mismatch for task {task.get('task_id')!r}: "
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
        raise ValueError(f"Pre-tokenized prompt must have at least 2 tokens (got {len(ids)})")
    if ids[0] != bos_token_id:
        raise ValueError(
            f"Pre-tokenized prompt must start with bos_token_id={bos_token_id} (got {ids[0]})"
        )
    if ids[1] == bos_token_id:
        raise ValueError(
            f"Double <bos> detected in pre-tokenized prompt: first two tokens are "
            f"[{ids[0]}, {ids[1]}] (bos_token_id={bos_token_id})"
        )
    total_required = len(ids) + int(max_new_tokens)
    if total_required > int(max_model_len):
        raise ValueError(
            f"Prompt + generation length overflow: len(ids)={len(ids)} + "
            f"max_new_tokens={max_new_tokens} = {total_required} > "
            f"max_model_len={max_model_len}"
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


def partition_perturbations_into_shards(
    perturbations: Sequence[Mapping[str, Any]],
    n_shards: int,
) -> list[list[dict[str, Any]]]:
    """Partition perturbations into balanced contiguous shards without splitting repeats."""
    if isinstance(n_shards, bool) or n_shards < 1:
        raise ValueError(f"n_shards must be >= 1 (got {n_shards!r})")
    total = len(perturbations)
    if total == 0:
        return []
    eff_shards = min(int(n_shards), total)
    base, rem = divmod(total, eff_shards)
    shards: list[list[dict[str, Any]]] = []
    offset = 0
    for shard_idx in range(eff_shards):
        size = base + (1 if shard_idx < rem else 0)
        shards.append([dict(item) for item in perturbations[offset : offset + size]])
        offset += size
    return shards


def expand_shard_tasks(shard_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand a compact perturbation-grouped shard manifest into flat standardized task dicts.

    Also accepts already-expanded manifests containing a ``tasks`` list.
    """
    if "tasks" in shard_manifest and isinstance(shard_manifest["tasks"], list):
        return [dict(t) for t in shard_manifest["tasks"]]

    context_id = str(shard_manifest["context_id"])
    max_new_tokens = int(shard_manifest.get("max_new_tokens", MAX_NEW_TOKENS))
    branch_defaults: Mapping[str, Mapping[str, Any]] = shard_manifest["branch_defaults"]

    tasks: list[dict[str, Any]] = []
    for pert in shard_manifest["perturbations"]:
        branch = str(pert["b"])
        bdef = branch_defaults[branch]
        decoder_name = str(bdef["decoder_name"])
        modality = str(bdef["modality"])
        concentration_um = bdef.get("concentration_um")
        perturbation_id = str(pert["pid"])
        name = str(pert["name"])
        smiles = pert.get("smiles")

        for repeat_entry in pert["repeats"]:
            repeat_idx, cell_idx, seed, prompt_sha256 = repeat_entry
            r_int = int(repeat_idx)
            c_int = int(cell_idx)
            task: dict[str, Any] = {
                "task_id": f"{context_id}|{perturbation_id}|r{r_int}",
                "context_id": context_id,
                "branch": branch,
                "decoder_name": decoder_name,
                "perturbation_id": perturbation_id,
                "name": name,
                "modality": modality,
                "repeat_idx": r_int,
                "cell_idx": c_int,
                "template_key": f"{branch}_{c_int}",
                "seed": int(seed),
                "max_new_tokens": max_new_tokens,
                "prompt_sha256": str(prompt_sha256),
            }
            if modality == "small_molecule":
                task["drug_name"] = name
                task["smiles"] = str(smiles)
                task["concentration_um"] = float(concentration_um)
            elif modality == "crispr_knockdown":
                task["gene_symbol"] = name.upper()
                task["concentration_um"] = None
            tasks.append(task)
    return tasks


def parse_and_dedup_stage1(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse Stage 1 ``+GENE``/``-GENE`` tokens with left-to-right first-occurrence-wins dedup.

    Enforces a single ``seen`` set across BOTH signs so ``set(up) & set(down) == set()``.
    """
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


def compute_stage1_reciprocal_weights(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
) -> dict[str, float]:
    """Compute signed reciprocal-rank weights ``w_r = ±1 / log2(r + 1)`` for deduplicated lists."""
    weights: dict[str, float] = {}
    for rank, gene in enumerate(up_genes, start=1):
        weights[gene] = 1.0 / math.log2(rank + 1)
    for rank, gene in enumerate(down_genes, start=1):
        weights[gene] = -1.0 / math.log2(rank + 1)
    return weights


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
    """Evaluate shard error, head-500 malformed, and full malformed rates.

    Enforces three safeguards once ``n_processed >= min_tasks``:
    - ``error_rate <= 0.01`` (1% runtime error cap)
    - ``head500_malformed_token_rate <= 0.01`` (1% cap on first 500 tokens where
      Stage 1 Top-100/Top-150 and Stage 2 biological signal reside)
    - ``malformed_token_rate <= 0.08`` (8% full-sequence defensive cap with
      Poisson headroom for rare late-tail repetition loops in ``tahoe_renorm``)
    """
    error_rate = float(n_errors) / float(max(1, n_processed))
    if n_total_tokens > 0:
        malformed_rate = 1.0 - (float(n_syntax_valid_tokens) / float(n_total_tokens))
    elif n_processed > n_errors:
        # Non-errored tasks produced zero tokens at all.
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


def load_completed_prompt_hashes(jsonl_path: Path) -> set[str]:
    """Return ``prompt_sha256`` keys that already completed with ``error is None``."""
    if not jsonl_path.exists():
        return set()
    completed: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        sha = rec.get("prompt_sha256")
        if isinstance(sha, str) and sha and rec.get("error") is None:
            completed.add(sha)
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


def _build_s2b_record(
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
        "task_id": task["task_id"],
        "context_id": task["context_id"],
        "branch": task["branch"],
        "decoder_name": task["decoder_name"],
        "perturbation_id": task["perturbation_id"],
        "name": task["name"],
        "modality": task["modality"],
        "repeat_idx": int(task["repeat_idx"]),
        "cell_idx": int(task["cell_idx"]),
        "seed": int(task["seed"]),
        "prompt_sha256": task["prompt_sha256"],
        "prompt_token_count": int(prompt_token_count),
        "generated_token_count": int(generated_token_count),
        "finish_reason": str(finish_reason),
        "raw_text": str(raw_text),
        "latency_sec": float(latency_sec),
        "gpu_name": str(gpu_name),
        "error": error,
    }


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


def execute_shard_with_engine(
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
    checkpoint_perts: int = DEFAULT_CHECKPOINT_PERTS,
    chunk_tasks: int | None = None,
    resume: bool = True,
    commit_fn: Callable[[], None] | None = None,
    reload_fn: Callable[[], None] | None = None,
    circuit_breaker_min_tasks: int = CIRCUIT_BREAKER_MIN_TASKS,
    max_error_rate: float = CIRCUIT_BREAKER_MAX_ERROR_RATE,
    max_head_malformed_rate: float = CIRCUIT_BREAKER_MAX_HEAD_MALFORMED_RATE,
    max_malformed_rate: float = CIRCUIT_BREAKER_MAX_MALFORMED_RATE,
) -> dict[str, Any]:
    """Execute a shard with resume, per-chunk isolation, <=50-pert commits, and circuit breaker.

    ``generate_batch_fn(chunk_tasks, chunk_ids)`` must return a list of
    ``(raw_text, generated_token_count, finish_reason)`` tuples aligned with
    ``chunk_tasks``.
    """
    if len(tasks) != len(input_ids_by_task):
        raise ValueError(
            f"tasks length ({len(tasks)}) != input_ids_by_task length ({len(input_ids_by_task)})"
        )
    if checkpoint_perts < 1:
        raise ValueError(f"checkpoint_perts must be >= 1 (got {checkpoint_perts})")

    if reload_fn is not None:
        reload_fn()

    if resume:
        done_hashes = load_completed_prompt_hashes(output_jsonl)
    else:
        done_hashes = set()
        for path in (output_jsonl, skipped_jsonl):
            if path.exists():
                path.unlink()
        if commit_fn is not None:
            commit_fn()

    pending_pairs: list[tuple[dict[str, Any], list[int]]] = []
    skipped_resumed = 0
    for task, ids in zip(tasks, input_ids_by_task, strict=True):
        if str(task["prompt_sha256"]) in done_hashes:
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
            "perturbations_per_min": 0.0,
            "n_commits": 0,
            "head500_malformed_token_rate": 0.0,
            "malformed_token_rate": 0.0,
            "n_late_tail_loop_seqs": 0,
            "circuit_breaker": evaluate_circuit_breaker(0, 0, 0, 0),
        }

    # Group pending pairs by (context_id, perturbation_id) for <= checkpoint_perts commits.
    pert_groups: list[list[tuple[dict[str, Any], list[int]]]] = []
    pert_index: dict[str, int] = {}
    for pair in pending_pairs:
        pid = f"{pair[0]['context_id']}|{pair[0]['perturbation_id']}"
        idx = pert_index.get(pid)
        if idx is None:
            pert_index[pid] = len(pert_groups)
            pert_groups.append([pair])
        else:
            pert_groups[idx].append(pair)

    checkpoint_batches = _iter_chunks(pert_groups, int(checkpoint_perts))
    eff_chunk_tasks = int(chunk_tasks) if chunk_tasks is not None and chunk_tasks >= 1 else None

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

    for pert_batch in checkpoint_batches:
        batch_pairs = [pair for group in pert_batch for pair in group]
        sub_chunks = (
            _iter_chunks(batch_pairs, eff_chunk_tasks)
            if eff_chunk_tasks is not None
            else [batch_pairs]
        )
        ok_records: list[dict[str, Any]] = []
        err_records: list[dict[str, Any]] = []

        for chunk in sub_chunks:
            c_tasks = [p[0] for p in chunk]
            c_ids = [p[1] for p in chunk]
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
                    rec = _build_s2b_record(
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
                # Isolate failures cleanly via single-task fallback without aborting the shard.
                for task, orig_ids in zip(c_tasks, c_ids, strict=True):
                    try:
                        t_s0 = time.perf_counter()
                        s_outputs = generate_batch_fn([task], [orig_ids])
                        s_elapsed = time.perf_counter() - t_s0
                        if len(s_outputs) != 1:
                            raise RuntimeError(f"Expected 1 output, got {len(s_outputs)}")
                        raw_text, gen_toks, finish_reason = s_outputs[0]
                        generation_wall_time_s += s_elapsed
                        rec = _build_s2b_record(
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
                            _build_s2b_record(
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

    n_ok = n_processed - n_errors
    tok_per_s = (
        float(total_generated_tokens) / generation_wall_time_s
        if generation_wall_time_s > 0.0
        else 0.0
    )
    perts_per_min = (
        (float(n_ok) / float(N_REPEATS)) / (generation_wall_time_s / 60.0)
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
        "perturbations_per_min": float(perts_per_min),
        "n_commits": int(n_commits),
        "head500_malformed_token_rate": float(cb_final["head500_malformed_token_rate"]),
        "malformed_token_rate": float(cb_final["malformed_token_rate"]),
        "n_late_tail_loop_seqs": int(n_late_tail_loop_seqs),
        "circuit_breaker": cb_final,
    }


# ---------------------------------------------------------------------------
# CPU Stage 1: --stage plan (compact manifests, 24 shards, 20-pert pilot)
# ---------------------------------------------------------------------------


def load_cellgemma_assets(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Load CellGemma controls, KG sentences, mean deltas, and Stage 2 NumPy decoders.

    Lazy-imports ``phenocel.*`` and ``huggingface_hub`` so GPU workers never
    require those dependencies at import time.
    """
    from phenocel.index.alignment import load_controls_sample
    from phenocel.inference.decoder_numpy import NumPyExpressionDecoder

    def _resolve(rel_path: str) -> Path:
        if artifacts_dir is not None:
            candidate = artifacts_dir / rel_path
            if candidate.exists():
                return candidate
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=MODEL_ID,
            filename=rel_path,
            revision=MODEL_REVISION,
        )
        return Path(downloaded)

    controls_path = _resolve("controls_sample.json")
    tahoe_controls = load_controls_sample(controls_path, "tahoe")
    k562_controls = load_controls_sample(controls_path, "k562")
    kg_sentences: dict[str, str] = json.loads(_resolve("kg_sentences.json").read_text("utf-8"))

    decoders: dict[str, Any] = {}
    mean_deltas: dict[str, dict[str, float]] = {}
    for dec_name in ("tahoe", "k562"):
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

    return {
        "tahoe_controls": tahoe_controls,
        "k562_controls": k562_controls,
        "kg_sentences": kg_sentences,
        "decoders": decoders,
        "mean_deltas": mean_deltas,
    }


def _read_catalog_rows(catalog_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import pyarrow.parquet as pq

    drugs_path = catalog_dir / "catalog_drugs_v0.1.parquet"
    crispr_path = catalog_dir / "catalog_crispr_v0.1.parquet"
    if not drugs_path.is_file():
        raise FileNotFoundError(f"Curated drugs catalog not found: {drugs_path}")
    if not crispr_path.is_file():
        raise FileNotFoundError(f"Curated CRISPR catalog not found: {crispr_path}")

    drugs_rows = pq.read_table(drugs_path).to_pylist()
    crispr_rows = pq.read_table(crispr_path).to_pylist()
    drugs_rows.sort(key=lambda r: str(r["perturbation_id"]))
    crispr_rows.sort(key=lambda r: str(r["perturbation_id"]))
    return drugs_rows, crispr_rows


def select_pilot_perturbations(
    drugs_rows: Sequence[Mapping[str, Any]],
    crispr_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Select the fixed stratified 20-perturbation micro-pilot panel deterministically.

    - 10 ``tahoe_solid`` drugs: 5 fixed anchors + 5 diverse MoAs.
    - 6 ``k562_aligned`` drugs: Imatinib, Vorinostat, Everolimus, Dasatinib,
      Bortezomib, Erlotinib.
    - 4 ``k562_crispr`` genes: ABL1, BCR, HDAC1, MTOR.
    """
    drugs_by_key: dict[str, dict[str, Any]] = {}
    for row in drugs_rows:
        for field in ("broad_pert_iname", "drug_name"):
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                drugs_by_key.setdefault(val.strip().lower(), dict(row))

    crispr_by_gene: dict[str, dict[str, Any]] = {
        str(row["gene_symbol"]).strip().upper(): dict(row) for row in crispr_rows
    }

    tahoe_selected: list[dict[str, Any]] = []
    used_pids: set[str] = set()
    used_moas: set[str] = set()
    for key in PILOT_TAHOE_ANCHOR_DRUGS:
        if key not in drugs_by_key:
            raise KeyError(f"Pilot tahoe_solid anchor drug {key!r} not found in catalog")
        row = drugs_by_key[key]
        tahoe_selected.append(row)
        used_pids.add(str(row["perturbation_id"]))
        moa = row.get("moa")
        if isinstance(moa, str) and moa.strip():
            used_moas.add(moa.strip().lower())

    # Pick 5 additional diverse-MoA drugs deterministically across sorted distinct MoAs.
    moa_rep: dict[str, dict[str, Any]] = {}
    sorted_drugs = sorted(
        drugs_rows,
        key=lambda r: (str(r.get("moa") or "").lower(), str(r["perturbation_id"])),
    )
    for row in sorted_drugs:
        pid = str(row["perturbation_id"])
        moa_raw = row.get("moa")
        if pid in used_pids or not isinstance(moa_raw, str) or not moa_raw.strip():
            continue
        moa_key = moa_raw.strip().lower()
        if moa_key in used_moas or moa_key in moa_rep:
            continue
        moa_rep[moa_key] = dict(row)

    diverse_moas = sorted(moa_rep.keys())
    if len(diverse_moas) < 5:
        # Fallback for tiny synthetic catalogs in unit tests.
        for row in drugs_rows:
            pid = str(row["perturbation_id"])
            if pid not in used_pids:
                tahoe_selected.append(dict(row))
                used_pids.add(pid)
            if len(tahoe_selected) == 10:
                break
    else:
        positions = np.linspace(0, len(diverse_moas) - 1, num=5)
        for pos in positions:
            chosen = moa_rep[diverse_moas[int(round(float(pos)))]]
            tahoe_selected.append(chosen)
            used_pids.add(str(chosen["perturbation_id"]))

    k562_drugs_selected: list[dict[str, Any]] = []
    for key in PILOT_K562_ANCHOR_DRUGS:
        if key not in drugs_by_key:
            raise KeyError(f"Pilot k562_aligned anchor drug {key!r} not found in catalog")
        k562_drugs_selected.append(drugs_by_key[key])

    k562_crispr_selected: list[dict[str, Any]] = []
    for gene in PILOT_K562_CRISPR_GENES:
        if gene not in crispr_by_gene:
            raise KeyError(f"Pilot k562_crispr gene {gene!r} not found in catalog")
        k562_crispr_selected.append(crispr_by_gene[gene])

    return {
        "tahoe_solid_drugs": tahoe_selected,
        "k562_aligned_drugs": k562_drugs_selected,
        "k562_aligned_crispr": k562_crispr_selected,
    }


def _build_perturbation_entry(
    *,
    context_id: str,
    branch: str,
    decoder_name: str,
    modality: str,
    perturbation_id: str,
    name: str,
    smiles: str | None,
    concentration_um: float | None,
    cell_indices: Sequence[int],
    templates: Mapping[str, Any],
    kg_sentences_subset: Mapping[str, str],
) -> tuple[dict[str, Any], int]:
    """Build one compact perturbation entry with 5 repeat SHA-256s and max approx word length."""
    from phenocel.inference.prompt_builder import (
        compute_prompt_sha256,
        format_perturbation_text,
        wrap_gemma4_turn,
    )
    from phenocel.schemas import PerturbationSpec

    if modality == "small_molecule":
        spec = PerturbationSpec(
            modality="small_molecule",
            context_id=context_id,  # type: ignore[arg-type]
            decoder_name=decoder_name,  # type: ignore[arg-type]
            drug_name=name,
            smiles=smiles,
            concentration_um=concentration_um,
        )
        pert_text = format_perturbation_text(spec, kg_sentences=None)
    else:
        spec = PerturbationSpec(
            modality="crispr_knockdown",
            context_id=context_id,  # type: ignore[arg-type]
            decoder_name=decoder_name,  # type: ignore[arg-type]
            gene_symbol=name.upper(),
        )
        pert_text = format_perturbation_text(spec, kg_sentences=kg_sentences_subset)

    preamble = str(templates["preamble"])
    cell_templates = templates["cell_templates"]
    repeats: list[list[Any]] = []
    max_words = 0

    for repeat_idx, cell_idx in enumerate(cell_indices):
        tpl = cell_templates[f"{branch}_{cell_idx}"]
        body = (
            f"{preamble}\n\n"
            f"{pert_text}\n\n"
            f"Source: {tpl['source_genes']}\n\n"
            f"Mean Global prediction: {tpl['baseline_genes']}\n"
            "Target: "
        )
        turn_prompt = wrap_gemma4_turn(body)
        sha = compute_prompt_sha256(turn_prompt)
        seed = compute_task_seed(context_id, perturbation_id, repeat_idx)
        repeats.append([int(repeat_idx), int(cell_idx), int(seed), sha])
        w_count = len(turn_prompt.split())
        if w_count > max_words:
            max_words = w_count

    entry: dict[str, Any] = {
        "pid": perturbation_id,
        "name": name,
        "b": branch,
        "repeats": repeats,
    }
    if modality == "small_molecule":
        entry["smiles"] = smiles
    return entry, max_words


def plan_s2b_manifests(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    artifacts_dir: Path | None = None,
    tahoe_shards: int = DEFAULT_TAHOE_SHARDS,
    k562_shards: int = DEFAULT_K562_SHARDS,
    n_repeats: int = N_REPEATS,
    concentration_um: float = CONCENTRATION_UM,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_model_len: int = MAX_MODEL_LEN,
    cell_strategy: str = DEFAULT_CELL_STRATEGY,
    max_manifest_bytes: int = MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    """Generate compact templates, 24 shard manifests, and the 20-pert pilot manifest."""
    from phenocel.index.alignment import (
        build_gene_alignment_map,
        renormalize_k562_to_tahoe,
        select_control_cell_indices,
        verify_source_ordinal_invariance,
    )
    from phenocel.inference.prompt_builder import (
        PromptBuilder,
        compute_mean_shift_baseline,
        format_top_genes,
    )
    from phenocel.schemas import PerturbationSpec

    drugs_rows, crispr_rows = _read_catalog_rows(catalog_dir)
    assets = load_cellgemma_assets(artifacts_dir=artifacts_dir)
    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    kg_all = assets["kg_sentences"]
    mean_deltas = assets["mean_deltas"]

    tahoe_cells = select_control_cell_indices(
        tahoe_ds, n_repeats, strategy=cell_strategy  # type: ignore[arg-type]
    )
    k562_cells = select_control_cell_indices(
        k562_ds, n_repeats, strategy=cell_strategy  # type: ignore[arg-type]
    )
    alignment = build_gene_alignment_map(k562_ds.genes, tahoe_ds.genes)

    # Precompute 15 (source_genes, baseline_genes) templates & verify 100% ordinal invariance.
    cell_templates: dict[str, dict[str, Any]] = {}
    ordinal_passed = 0
    for c_idx in tahoe_cells:
        ctrl = tahoe_ds.expression_matrix[c_idx]
        baseline = compute_mean_shift_baseline(ctrl, tahoe_ds.genes, mean_deltas["tahoe"])
        cell_templates[f"tahoe_native_{c_idx}"] = {
            "source_genes": format_top_genes(ctrl, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(baseline, tahoe_ds.genes, k=1000),
        }

    for c_idx in k562_cells:
        k_ctrl = k562_ds.expression_matrix[c_idx]
        k_renorm = renormalize_k562_to_tahoe(
            k_ctrl, k562_ds.genes, tahoe_ds.genes, alignment=alignment
        )
        if not verify_source_ordinal_invariance(
            k_ctrl, k562_ds.genes, k_renorm, tahoe_ds.genes, top_k=1000, alignment=alignment
        ):
            raise RuntimeError(
                f"K562->Tahoe Source: ordinal invariance failed for control cell {c_idx}"
            )
        ordinal_passed += 1

        renorm_base = compute_mean_shift_baseline(k_renorm, tahoe_ds.genes, mean_deltas["tahoe"])
        cell_templates[f"tahoe_renorm_{c_idx}"] = {
            "source_genes": format_top_genes(k_renorm, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(renorm_base, tahoe_ds.genes, k=1000),
        }

        k_base = compute_mean_shift_baseline(k_ctrl, k562_ds.genes, mean_deltas["k562"])
        cell_templates[f"k562_crispr_{c_idx}"] = {
            "source_genes": format_top_genes(k_ctrl, k562_ds.genes, k=1000),
            "baseline_genes": format_top_genes(k_base, k562_ds.genes, k=1000),
        }

    # Restrict kg_sentences strictly to curated CRISPRi genes (428, never all 19,881).
    kg_upper = {str(k).upper(): str(v) for k, v in kg_all.items()}
    kg_subset: dict[str, str] = {}
    for row in crispr_rows:
        gene = str(row["gene_symbol"]).strip().upper()
        if gene not in kg_upper:
            raise KeyError(f"Curated CRISPRi gene {gene!r} missing from kg_sentences.json")
        kg_subset[gene] = kg_upper[gene]

    templates_payload: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "index_version": INDEX_VERSION,
        "preamble": PREAMBLE,
        "cell_strategy": cell_strategy,
        "tahoe_cell_indices": list(tahoe_cells),
        "k562_cell_indices": list(k562_cells),
        "cell_templates": cell_templates,
        "kg_sentences": kg_subset,
        "gene_vocabs": {
            "tahoe": " ".join(tahoe_ds.genes),
            "k562": " ".join(k562_ds.genes),
        },
    }

    # Build compact perturbation entries for both contexts.
    tahoe_entries: list[dict[str, Any]] = []
    k562_entries: list[dict[str, Any]] = []
    max_prompt_words = 0

    for row in drugs_rows:
        t_entry, w_t = _build_perturbation_entry(
            context_id="tahoe_solid",
            branch="tahoe_native",
            decoder_name="tahoe",
            modality="small_molecule",
            perturbation_id=str(row["perturbation_id"]),
            name=str(row["drug_name"]),
            smiles=str(row["smiles_canonical"]),
            concentration_um=concentration_um,
            cell_indices=tahoe_cells,
            templates=templates_payload,
            kg_sentences_subset=kg_subset,
        )
        tahoe_entries.append(t_entry)
        max_prompt_words = max(max_prompt_words, w_t)

        k_entry, w_k = _build_perturbation_entry(
            context_id="k562_aligned",
            branch="tahoe_renorm",
            decoder_name="tahoe",
            modality="small_molecule",
            perturbation_id=str(row["perturbation_id"]),
            name=str(row["drug_name"]),
            smiles=str(row["smiles_canonical"]),
            concentration_um=concentration_um,
            cell_indices=k562_cells,
            templates=templates_payload,
            kg_sentences_subset=kg_subset,
        )
        k562_entries.append(k_entry)
        max_prompt_words = max(max_prompt_words, w_k)

    for row in crispr_rows:
        c_entry, w_c = _build_perturbation_entry(
            context_id="k562_aligned",
            branch="k562_crispr",
            decoder_name="k562",
            modality="crispr_knockdown",
            perturbation_id=str(row["perturbation_id"]),
            name=str(row["gene_symbol"]).strip().upper(),
            smiles=None,
            concentration_um=None,
            cell_indices=k562_cells,
            templates=templates_payload,
            kg_sentences_subset=kg_subset,
        )
        k562_entries.append(c_entry)
        max_prompt_words = max(max_prompt_words, w_c)

    # Verify bit-exact SHA-256 parity against PromptBuilder on all 3 branches.
    pb = PromptBuilder(kg_sentences=kg_subset)
    if drugs_rows:
        sample_drug = drugs_rows[0]
        c0_t = tahoe_cells[0]
        t_ctrl0 = tahoe_ds.expression_matrix[c0_t]
        t_base0 = compute_mean_shift_baseline(t_ctrl0, tahoe_ds.genes, mean_deltas["tahoe"])
        _, expected_sha_t = pb.build_with_hash(
            PerturbationSpec(
                modality="small_molecule",
                context_id="tahoe_solid",
                decoder_name="tahoe",
                drug_name=str(sample_drug["drug_name"]),
                smiles=str(sample_drug["smiles_canonical"]),
                concentration_um=concentration_um,
            ),
            tahoe_ds.genes,
            t_ctrl0,
            t_base0,
        )
        if tahoe_entries[0]["repeats"][0][3] != expected_sha_t:
            raise AssertionError("tahoe_native prompt SHA-256 parity check failed")

        c0_k = k562_cells[0]
        k_renorm0 = renormalize_k562_to_tahoe(
            k562_ds.expression_matrix[c0_k], k562_ds.genes, tahoe_ds.genes, alignment=alignment
        )
        kr_base0 = compute_mean_shift_baseline(k_renorm0, tahoe_ds.genes, mean_deltas["tahoe"])
        _, expected_sha_kr = pb.build_with_hash(
            PerturbationSpec(
                modality="small_molecule",
                context_id="k562_aligned",
                decoder_name="tahoe",
                drug_name=str(sample_drug["drug_name"]),
                smiles=str(sample_drug["smiles_canonical"]),
                concentration_um=concentration_um,
            ),
            tahoe_ds.genes,
            k_renorm0,
            kr_base0,
        )
        if k562_entries[0]["repeats"][0][3] != expected_sha_kr:
            raise AssertionError("tahoe_renorm prompt SHA-256 parity check failed")

    if crispr_rows:
        sample_crispr = crispr_rows[0]
        c0_k = k562_cells[0]
        k_ctrl0 = k562_ds.expression_matrix[c0_k]
        k_base0 = compute_mean_shift_baseline(k_ctrl0, k562_ds.genes, mean_deltas["k562"])
        _, expected_sha_kc = pb.build_with_hash(
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="k562",
                gene_symbol=str(sample_crispr["gene_symbol"]).strip().upper(),
            ),
            k562_ds.genes,
            k_ctrl0,
            k_base0,
        )
        first_crispr_entry = k562_entries[len(drugs_rows)]
        if first_crispr_entry["repeats"][0][3] != expected_sha_kc:
            raise AssertionError("k562_crispr prompt SHA-256 parity check failed")

    # Partition into 11 tahoe_solid + 13 k562_aligned shards (perturbations never split).
    tahoe_partitioned = partition_perturbations_into_shards(tahoe_entries, tahoe_shards)
    k562_partitioned = partition_perturbations_into_shards(k562_entries, k562_shards)

    manifests_dir = work_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    for ctx_name in ("tahoe_solid", "k562_aligned"):
        ctx_m_dir = manifests_dir / ctx_name
        ctx_m_dir.mkdir(parents=True, exist_ok=True)
        for stale in ctx_m_dir.glob("shard_*.json"):
            stale.unlink()

    templates_path = manifests_dir / "templates.json"
    templates_path.write_text(
        json.dumps(templates_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )

    branch_defaults_by_ctx: dict[str, dict[str, dict[str, Any]]] = {
        "tahoe_solid": {
            "tahoe_native": {
                "decoder_name": "tahoe",
                "modality": "small_molecule",
                "concentration_um": float(concentration_um),
            }
        },
        "k562_aligned": {
            "tahoe_renorm": {
                "decoder_name": "tahoe",
                "modality": "small_molecule",
                "concentration_um": float(concentration_um),
            },
            "k562_crispr": {
                "decoder_name": "k562",
                "modality": "crispr_knockdown",
                "concentration_um": None,
            },
        },
    }

    shard_files: list[Path] = []
    shard_counts: dict[str, int] = {}
    for ctx_id, parts in (
        ("tahoe_solid", tahoe_partitioned),
        ("k562_aligned", k562_partitioned),
    ):
        shard_counts[ctx_id] = len(parts)
        for s_idx, perts in enumerate(parts):
            shard_payload = {
                "context_id": ctx_id,
                "shard_idx": s_idx,
                "n_shards": len(parts),
                "max_new_tokens": int(max_new_tokens),
                "max_model_len": int(max_model_len),
                "branch_defaults": branch_defaults_by_ctx[ctx_id],
                "perturbations": perts,
            }
            # Spot-check round-trip worker prompt reconstruction & SHA-256 verification.
            expanded = expand_shard_tasks(shard_payload)
            if expanded:
                reconstruct_turn_prompt(expanded[0], templates_payload, verify_sha256=True)

            s_path = manifests_dir / ctx_id / f"shard_{s_idx:03d}.json"
            s_path.write_text(
                json.dumps(shard_payload, separators=(",", ":"), ensure_ascii=False),
                encoding="utf-8",
                newline="\n",
            )
            shard_files.append(s_path)

    # Build stratified 20-perturbation (100-task) pilot_tasks.json.
    pilot_groups = select_pilot_perturbations(drugs_rows, crispr_rows)
    tahoe_by_pid = {e["pid"]: e for e in tahoe_entries}
    k562_by_pid = {e["pid"]: e for e in k562_entries}

    pilot_tasks: list[dict[str, Any]] = []
    for ctx_id, group_key, lookup in (
        ("tahoe_solid", "tahoe_solid_drugs", tahoe_by_pid),
        ("k562_aligned", "k562_aligned_drugs", k562_by_pid),
        ("k562_aligned", "k562_aligned_crispr", k562_by_pid),
    ):
        entries = [lookup[str(r["perturbation_id"])] for r in pilot_groups[group_key]]
        mini_manifest = {
            "context_id": ctx_id,
            "max_new_tokens": int(max_new_tokens),
            "branch_defaults": branch_defaults_by_ctx[ctx_id],
            "perturbations": entries,
        }
        pilot_tasks.extend(expand_shard_tasks(mini_manifest))

    for pt in pilot_tasks:
        reconstruct_turn_prompt(pt, templates_payload, verify_sha256=True)

    pilot_path = manifests_dir / "pilot_tasks.json"
    pilot_path.write_text(
        json.dumps(
            {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "max_model_len": int(max_model_len),
                "max_new_tokens": int(max_new_tokens),
                "n_perturbations": len(pilot_tasks) // max(1, n_repeats),
                "n_tasks": len(pilot_tasks),
                "tasks": pilot_tasks,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )

    # Verify total compact manifest byte budget (< 5 MiB).
    all_manifest_files = [templates_path, pilot_path, *shard_files]
    total_manifest_bytes = sum(p.stat().st_size for p in all_manifest_files)
    if total_manifest_bytes >= max_manifest_bytes:
        raise RuntimeError(
            f"Total manifest size {total_manifest_bytes:,} bytes exceeds strict budget "
            f"{max_manifest_bytes:,} bytes (5 MiB)"
        )

    n_tahoe_tasks = len(tahoe_entries) * n_repeats
    n_k562_drug_tasks = len(drugs_rows) * n_repeats
    n_k562_crispr_tasks = len(crispr_rows) * n_repeats
    n_total_tasks = n_tahoe_tasks + n_k562_drug_tasks + n_k562_crispr_tasks

    summary: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "index_version": INDEX_VERSION,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "cell_strategy": cell_strategy,
        "tahoe_cell_indices": list(tahoe_cells),
        "k562_cell_indices": list(k562_cells),
        "k562_ordinal_invariance_passed": ordinal_passed,
        "k562_ordinal_invariance_total": len(k562_cells),
        "n_repeats": int(n_repeats),
        "concentration_um": float(concentration_um),
        "max_new_tokens": int(max_new_tokens),
        "max_model_len": int(max_model_len),
        "max_prompt_words_approx": int(max_prompt_words),
        "n_drugs": len(drugs_rows),
        "n_crispr": len(crispr_rows),
        "n_perturbations": {
            "tahoe_solid": len(tahoe_entries),
            "k562_aligned": len(k562_entries),
            "total": len(tahoe_entries) + len(k562_entries),
        },
        "n_tasks_by_branch": {
            "tahoe_native": n_tahoe_tasks,
            "tahoe_renorm": n_k562_drug_tasks,
            "k562_crispr": n_k562_crispr_tasks,
        },
        "n_tasks_total": n_total_tasks,
        "n_pilot_tasks": len(pilot_tasks),
        "shard_counts": shard_counts,
        "n_shards_total": sum(shard_counts.values()),
        "templates_bytes": int(templates_path.stat().st_size),
        "pilot_manifest_bytes": int(pilot_path.stat().st_size),
        "shards_manifest_bytes": int(sum(p.stat().st_size for p in shard_files)),
        "total_manifest_bytes": int(total_manifest_bytes),
        "max_manifest_bytes": int(max_manifest_bytes),
        "manifests_dir": str(manifests_dir),
    }
    plan_summary_path = work_dir / "plan_summary.json"
    plan_summary_path.parent.mkdir(parents=True, exist_ok=True)
    plan_summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


# ---------------------------------------------------------------------------
# CPU Stage 2: --stage pilot fidelity evaluation & cost projection
# ---------------------------------------------------------------------------


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return 0.0
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(dx, dy) / denom))))


def _consensus_wbar_by_perturbation(
    records: Sequence[Mapping[str, Any]],
    vocab_by_branch: Mapping[str, frozenset[str]],
) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for rec in records:
        if rec.get("error") is not None:
            continue
        key = f"{rec['context_id']}|{rec['perturbation_id']}"
        grouped.setdefault(key, []).append(rec)

    consensus: dict[str, dict[str, float]] = {}
    for key, recs in grouped.items():
        acc: dict[str, float] = {}
        n_valid = len(recs)
        for rec in recs:
            branch = str(rec.get("branch", "tahoe_native"))
            vocab = vocab_by_branch.get(branch) or next(iter(vocab_by_branch.values()))
            up, down, _ = parse_and_dedup_stage1(str(rec.get("raw_text") or ""), vocab)
            w = compute_stage1_reciprocal_weights(up, down)
            for gene, val in w.items():
                acc[gene] = acc.get(gene, 0.0) + val
        consensus[key] = {g: v / float(n_valid) for g, v in acc.items()}
    return consensus


def _mean_wbar_pearson(
    cand_consensus: Mapping[str, Mapping[str, float]],
    base_consensus: Mapping[str, Mapping[str, float]],
) -> float:
    common_keys = sorted(set(cand_consensus.keys()) & set(base_consensus.keys()))
    if not common_keys:
        return 0.0
    pearsons: list[float] = []
    for key in common_keys:
        wc = cand_consensus[key]
        wb = base_consensus[key]
        genes = sorted(set(wc.keys()) | set(wb.keys()))
        if len(genes) < 2:
            pearsons.append(1.0 if wc == wb else 0.0)
            continue
        vc = np.array([wc.get(g, 0.0) for g in genes], dtype=np.float64)
        vb = np.array([wb.get(g, 0.0) for g in genes], dtype=np.float64)
        pearsons.append(_safe_pearson(vc, vb))
    return float(np.mean(pearsons))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def evaluate_pilot_configs(
    pilot_dir: Path,
    config_metrics: Mapping[str, Mapping[str, Any]],
    templates: Mapping[str, Any],
    *,
    total_tasks_by_branch: Mapping[str, int] | None = None,
    gpu: str = DEFAULT_GPU,
    max_workers: int = DEFAULT_MAX_WORKERS,
    baseline_name: str = "baseline_c32",
) -> dict[str, Any]:
    """Evaluate all 4 pilot configs against ``baseline_c32`` and select the fastest valid config."""
    vocabs = get_template_gene_vocabs(templates)
    tahoe_set = frozenset(vocabs["tahoe"])
    k562_set = frozenset(vocabs["k562"])
    vocab_by_branch = {
        "tahoe_native": tahoe_set,
        "tahoe_renorm": tahoe_set,
        "k562_crispr": k562_set,
    }

    records_by_cfg: dict[str, list[dict[str, Any]]] = {}
    stats_by_cfg: dict[str, dict[str, Any]] = {}
    consensus_by_cfg: dict[str, dict[str, dict[str, float]]] = {}

    for cfg_name, metrics in config_metrics.items():
        if metrics.get("status") != "ok":
            stats_by_cfg[cfg_name] = {
                "config_name": cfg_name,
                "status": str(metrics.get("status", "failed")),
                "error": metrics.get("error"),
                "passes_fidelity_gate": False,
                "gate_failures": [f"status={metrics.get('status')}: {metrics.get('error')}"],
                "tokens_per_s": 0.0,
                "model_load_time_s": float(metrics.get("model_load_time_s", 0.0)),
                "vllm_config": metrics.get("vllm_config"),
            }
            continue

        jsonl_path = pilot_dir / f"{cfg_name}.jsonl"
        recs = _load_jsonl(jsonl_path)
        records_by_cfg[cfg_name] = recs

        n_errors = sum(1 for r in recs if r.get("error") is not None) + int(
            metrics.get("n_errors", 0) if not recs else 0
        )
        n_empty = 0
        tot_tok = 0
        syn_tok = 0
        voc_tok = 0
        up_fracs: list[float] = []
        lengths: list[int] = []

        for r in recs:
            if r.get("error") is not None:
                continue
            branch = str(r.get("branch", "tahoe_native"))
            vocab = vocab_by_branch.get(branch, tahoe_set)
            up, down, st = parse_and_dedup_stage1(str(r.get("raw_text") or ""), vocab)
            if st["n_total_tokens"] == 0 or (len(up) + len(down) == 0):
                n_empty += 1
            tot_tok += st["n_total_tokens"]
            syn_tok += st["n_syntax_valid"]
            voc_tok += st["n_vocab_valid"]
            n_signed = len(up) + len(down)
            if n_signed > 0:
                up_fracs.append(float(len(up)) / float(n_signed))
            lengths.append(int(r.get("generated_token_count", st["n_total_tokens"])))

        syntax_valid_rate = float(syn_tok) / float(tot_tok) if tot_tok > 0 else 0.0
        vocab_valid_rate = float(voc_tok) / float(tot_tok) if tot_tok > 0 else 0.0
        mean_tokens = float(np.mean(lengths)) if lengths else 0.0
        mean_up_frac = float(np.mean(up_fracs)) if up_fracs else 0.0
        consensus_by_cfg[cfg_name] = _consensus_wbar_by_perturbation(recs, vocab_by_branch)

        stats_by_cfg[cfg_name] = {
            "config_name": cfg_name,
            "status": "ok",
            "error": None,
            "n_records": len(recs),
            "n_errors": int(n_errors),
            "n_empty": int(n_empty),
            "syntax_valid_rate": syntax_valid_rate,
            "vocab_valid_rate": vocab_valid_rate,
            "mean_tokens": mean_tokens,
            "mean_up_frac": mean_up_frac,
            "tokens_per_s": float(metrics.get("tokens_per_s", 0.0)),
            "perturbations_per_min": float(metrics.get("perturbations_per_min", 0.0)),
            "model_load_time_s": float(metrics.get("model_load_time_s", 0.0)),
            "generation_wall_time_s": float(metrics.get("generation_wall_time_s", 0.0)),
            "max_prompt_tokens": int(metrics.get("max_prompt_tokens", 0)),
            "enforce_eager": bool(metrics.get("enforce_eager", False)),
            "vllm_config": metrics.get("vllm_config"),
            "package_versions": metrics.get("package_versions"),
        }

    base_stats = stats_by_cfg.get(baseline_name)
    base_consensus = consensus_by_cfg.get(baseline_name, {})

    passing: list[dict[str, Any]] = []
    for cfg_name, st in stats_by_cfg.items():
        if st.get("status") != "ok":
            continue
        failures: list[str] = []
        if st["n_records"] == 0:
            failures.append("n_records == 0")
        if st["n_errors"] != 0:
            failures.append(f"n_errors={st['n_errors']} != 0")
        if st["n_empty"] != 0:
            failures.append(f"n_empty={st['n_empty']} != 0")
        if st["syntax_valid_rate"] <= 0.99:
            failures.append(f"syntax_valid_rate={st['syntax_valid_rate']:.5f} <= 0.99")
        if st["vocab_valid_rate"] <= 0.99:
            failures.append(f"vocab_valid_rate={st['vocab_valid_rate']:.5f} <= 0.99")

        if base_stats is not None and base_stats.get("status") == "ok":
            if cfg_name == baseline_name:
                length_ratio = 1.0
                delta_up_frac = 0.0
                w_bar_pearson = 1.0
            else:
                b_mean = float(base_stats["mean_tokens"])
                length_ratio = (st["mean_tokens"] / b_mean) if b_mean > 0.0 else 0.0
                delta_up_frac = st["mean_up_frac"] - float(base_stats["mean_up_frac"])
                w_bar_pearson = _mean_wbar_pearson(consensus_by_cfg[cfg_name], base_consensus)
        else:
            length_ratio = 1.0
            delta_up_frac = 0.0
            w_bar_pearson = 1.0

        if not (0.85 <= length_ratio <= 1.15):
            failures.append(f"length_ratio={length_ratio:.4f} outside [0.85, 1.15]")
        if abs(delta_up_frac) > 0.05:
            failures.append(f"|delta_up_frac|={abs(delta_up_frac):.4f} > 0.05")
        if w_bar_pearson < 0.80:
            failures.append(f"w_bar_pearson={w_bar_pearson:.4f} < 0.80")

        st["length_ratio"] = float(length_ratio)
        st["delta_up_frac"] = float(delta_up_frac)
        st["w_bar_pearson_vs_baseline"] = float(w_bar_pearson)
        st["gate_failures"] = failures
        st["passes_fidelity_gate"] = len(failures) == 0
        if st["passes_fidelity_gate"]:
            passing.append(st)

    passing.sort(key=lambda item: float(item["tokens_per_s"]), reverse=True)
    winner = passing[0] if passing else None

    # Compute exact revised GPU-hours and gross/net USD projection for all 29,770 generations.
    branch_counts = dict(
        total_tasks_by_branch
        or {
            "tahoe_native": 2763 * N_REPEATS,
            "tahoe_renorm": 2763 * N_REPEATS,
            "k562_crispr": 428 * N_REPEATS,
        }
    )
    projection: dict[str, Any] | None = None
    if winner is not None and float(winner["tokens_per_s"]) > 0.0:
        winner_recs = records_by_cfg.get(str(winner["config_name"]), [])
        measured_branch_means: dict[str, float] = {}
        for branch_name, fallback_mean in S1B_FALLBACK_MEAN_TOKENS_4096.items():
            b_lens = [
                int(r["generated_token_count"])
                for r in winner_recs
                if r.get("branch") == branch_name and r.get("error") is None
            ]
            measured_branch_means[branch_name] = (
                float(np.mean(b_lens)) if b_lens else float(fallback_mean)
            )

        projected_total_tokens = sum(
            float(branch_counts.get(b, 0)) * measured_branch_means[b]
            for b in ("tahoe_native", "tahoe_renorm", "k562_crispr")
        )
        gen_gpu_seconds = projected_total_tokens / float(winner["tokens_per_s"])
        cold_start_gpu_seconds = float(max_workers) * float(winner["model_load_time_s"])
        total_gpu_hours = (gen_gpu_seconds + cold_start_gpu_seconds) / 3600.0
        hourly_usd = float(GPU_HOURLY_USD.get(gpu, GPU_HOURLY_USD[DEFAULT_GPU]))
        gross_usd = total_gpu_hours * hourly_usd
        net_usd_after_starter = max(0.0, gross_usd - STARTER_CREDIT_USD)

        projection = {
            "gpu": gpu,
            "gpu_hourly_usd": hourly_usd,
            "max_workers": int(max_workers),
            "total_tasks": int(sum(branch_counts.values())),
            "tasks_by_branch": branch_counts,
            "measured_mean_tokens_by_branch": measured_branch_means,
            "projected_total_tokens": float(projected_total_tokens),
            "winner_tokens_per_s": float(winner["tokens_per_s"]),
            "winner_model_load_time_s": float(winner["model_load_time_s"]),
            "generation_gpu_hours": float(gen_gpu_seconds / 3600.0),
            "cold_start_gpu_hours": float(cold_start_gpu_seconds / 3600.0),
            "total_gpu_hours": float(total_gpu_hours),
            "estimated_wall_time_minutes": float((total_gpu_hours * 60.0) / max(1, max_workers)),
            "gross_usd": float(gross_usd),
            "starter_credit_usd": float(STARTER_CREDIT_USD),
            "net_usd_after_starter": float(net_usd_after_starter),
        }

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "baseline_config": baseline_name,
        "configs": stats_by_cfg,
        "winner_config_name": winner["config_name"] if winner is not None else None,
        "winner_vllm_config": winner.get("vllm_config") if winner is not None else None,
        "projection": projection,
    }


# ---------------------------------------------------------------------------
# CPU Stage 5: --stage build-cpu (Stage 1 CSR + Stage 2 NumPy + Nulls)
# ---------------------------------------------------------------------------


def get_metadata_parquet_schema() -> Any:
    """Return the exact 25-column PyArrow schema for ``metadata.parquet``."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("row_index", pa.int32(), nullable=False),
            pa.field("perturbation_id", pa.string(), nullable=False),
            pa.field("name", pa.string(), nullable=False),
            pa.field("benchmark_alias", pa.string(), nullable=True),
            pa.field("modality", pa.string(), nullable=False),
            pa.field("smiles_canonical", pa.string(), nullable=True),
            pa.field("inchikey", pa.string(), nullable=True),
            pa.field("concentration_um", pa.float64(), nullable=True),
            pa.field("gene_target", pa.string(), nullable=True),
            pa.field("moa", pa.string(), nullable=True),
            pa.field("moa_list", pa.list_(pa.string()), nullable=False),
            pa.field("clinical_phase", pa.string(), nullable=True),
            pa.field("inclusion_tier", pa.string(), nullable=False),
            pa.field("known_targets", pa.list_(pa.string()), nullable=False),
            pa.field("merged_synonyms", pa.list_(pa.string()), nullable=False),
            pa.field("decoder_used", pa.string(), nullable=False),
            pa.field("n_valid_repeats", pa.int32(), nullable=False),
            pa.field("stage1_nnz", pa.int32(), nullable=False),
            pa.field("stage1_mean_directional_stability", pa.float32(), nullable=False),
            # 6 derived columns overwritten by build_null_distributions_for_context:
            pa.field("promiscuity_score", pa.float32(), nullable=False),
            pa.field("viability_stress_score", pa.float32(), nullable=False),
            pa.field("viability_stress_raw_cosine", pa.float32(), nullable=False),
            pa.field("stress_genes_triggered", pa.list_(pa.string()), nullable=False),
            pa.field("l2_offtarget_norm", pa.float32(), nullable=False),
            pa.field("stage2_l2_norm", pa.float32(), nullable=False),
        ]
    )


def reconstruct_perturbation_vectors(
    repeat_records: Sequence[Mapping[str, Any]],
    *,
    native_genes: Sequence[str],
    context_genes: Sequence[str],
    native_to_context_indices: np.ndarray | None,
    decoder: Any,
    ctrl_by_cell: Mapping[int, np.ndarray],
    baseline_by_cell: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    """Reconstruct Stage 1 sparse weights and Stage 2 float16 LFC for one perturbation.

    Strict scientific ordering:
    1. Parse & left-to-right deduplicate Stage 1 tokens on ``native_genes`` across BOTH signs.
    2. Run Stage 2 ``NumPyExpressionDecoder.reconstruct`` on ``native_genes`` BEFORE slicing
       to ``shared_18127``, applying defensive ``np.maximum(0.0, pred_expr)`` clamp.
    3. Compute ``lfc_native = pred_expr - ctrl_native``, average across valid repeats in
       ``float64``, project to ``context_genes`` (``shared_18127`` for ``k562_aligned``),
       and cast to ``float16``.
    4. For Stage 1, filter deduplicated ``(up_native, down_native)`` to ``context_genes``
       BEFORE computing compact reciprocal ranks ``w_r = ±1 / log2(r + 1)``.
    """
    native_vocab = frozenset(g.upper() for g in native_genes)
    context_col_map: dict[str, int] = {g.upper(): idx for idx, g in enumerate(context_genes)}
    n_native = len(native_genes)

    valid_recs = [r for r in repeat_records if r.get("error") is None]
    n_valid = len(valid_recs)
    if n_valid == 0:
        return {
            "n_valid_repeats": 0,
            "stage1_cols": np.empty(0, dtype=np.int32),
            "stage1_vals": np.empty(0, dtype=np.float32),
            "stage1_nnz": 0,
            "stage1_mean_directional_stability": 0.0,
            "stage2_lfc_f16": np.zeros(len(context_genes), dtype=np.float16),
        }

    w_sum: dict[int, float] = {}
    sign_sum: dict[int, int] = {}
    lfc_accum = np.zeros(n_native, dtype=np.float64)

    for rec in valid_recs:
        c_idx = int(rec["cell_idx"])
        ctrl_native = ctrl_by_cell[c_idx]
        baseline_native = baseline_by_cell[c_idx]

        up_native, down_native, _ = parse_and_dedup_stage1(
            str(rec.get("raw_text") or ""), native_vocab
        )

        # Stage 2 on native vocab BEFORE any projection to shared_18127.
        pred_expr, _raw_lfc = decoder.reconstruct(
            (up_native, down_native),
            native_genes,
            ctrl_native,
            baseline_native,
        )
        pred_expr_clamped = np.maximum(np.float32(0.0), pred_expr)
        lfc_native = pred_expr_clamped - ctrl_native.astype(np.float32, copy=False)
        lfc_accum += lfc_native.astype(np.float64)

        # Stage 1: filter to context_genes BEFORE computing compact ranks.
        up_ctx = [g for g in up_native if g in context_col_map]
        down_ctx = [g for g in down_native if g in context_col_map]

        for rank, gene in enumerate(up_ctx, start=1):
            col = context_col_map[gene]
            w_sum[col] = w_sum.get(col, 0.0) + (1.0 / math.log2(rank + 1))
            sign_sum[col] = sign_sum.get(col, 0) + 1
        for rank, gene in enumerate(down_ctx, start=1):
            col = context_col_map[gene]
            w_sum[col] = w_sum.get(col, 0.0) - (1.0 / math.log2(rank + 1))
            sign_sum[col] = sign_sum.get(col, 0) - 1

    lfc_mean_native = lfc_accum / float(n_valid)
    if native_to_context_indices is not None:
        lfc_ctx = lfc_mean_native[native_to_context_indices]
    else:
        lfc_ctx = lfc_mean_native
    if not bool(np.all(np.isfinite(lfc_ctx))):
        raise ValueError("Non-finite Stage 2 LFC encountered during CPU reconstruction")
    lfc_f16 = lfc_ctx.astype(np.float16)
    if not bool(np.all(np.isfinite(lfc_f16))):
        raise ValueError("Stage 2 float16 cast overflowed to Inf/NaN")

    cols_sorted = sorted(w_sum.keys())
    nz_cols: list[int] = []
    nz_vals: list[float] = []
    for col in cols_sorted:
        val = float(np.float32(w_sum[col] / float(n_valid)))
        if val != 0.0:
            nz_cols.append(col)
            nz_vals.append(val)

    if sign_sum:
        stabilities = [abs(float(s)) / float(n_valid) for s in sign_sum.values()]
        mean_stability = float(np.mean(stabilities))
    else:
        mean_stability = 0.0

    return {
        "n_valid_repeats": int(n_valid),
        "stage1_cols": np.asarray(nz_cols, dtype=np.int32),
        "stage1_vals": np.asarray(nz_vals, dtype=np.float32),
        "stage1_nnz": len(nz_cols),
        "stage1_mean_directional_stability": float(mean_stability),
        "stage2_lfc_f16": lfc_f16,
    }


def _import_build_null_distributions() -> Any:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_null_distributions as bnd

    return bnd


def _load_shard_records_for_context(
    shards_dir: Path,
    context_id: str,
) -> dict[str, list[dict[str, Any]]]:
    """Load and deduplicate valid generation records keyed by ``perturbation_id``."""
    ctx_dir = shards_dir / context_id
    if not ctx_dir.is_dir():
        raise FileNotFoundError(f"Shard JSONL directory not found: {ctx_dir}")

    shard_paths = sorted(
        p for p in ctx_dir.glob("shard_*.jsonl") if not p.name.endswith("_skipped.jsonl")
    )
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.jsonl files found in {ctx_dir}")

    # Deduplicate by prompt_sha256 (last valid non-error record wins).
    by_sha: dict[str, dict[str, Any]] = {}
    for path in shard_paths:
        for rec in _load_jsonl(path):
            if rec.get("error") is not None:
                continue
            sha = str(rec.get("prompt_sha256") or "")
            if sha:
                by_sha[sha] = rec

    by_pid: dict[str, list[dict[str, Any]]] = {}
    for rec in by_sha.values():
        pid = str(rec["perturbation_id"])
        by_pid.setdefault(pid, []).append(rec)
    for pid in by_pid:
        by_pid[pid].sort(key=lambda r: int(r.get("repeat_idx", 0)))
    return by_pid


def build_context_index_cpu(
    *,
    context_id: str,
    drugs_rows: Sequence[Mapping[str, Any]],
    crispr_rows: Sequence[Mapping[str, Any]],
    shards_dir: Path,
    output_dir: Path,
    assets: Mapping[str, Any],
    cell_strategy: str = DEFAULT_CELL_STRATEGY,
    n_repeats: int = N_REPEATS,
    concentration_um: float = CONCENTRATION_UM,
    allow_missing_perturbations: bool = False,
) -> dict[str, Any]:
    """Build all 5 immutable index artifacts for one context and run null calibration."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy import sparse

    from phenocel.index.alignment import (
        build_gene_alignment_map,
        renormalize_k562_to_tahoe,
        select_control_cell_indices,
    )
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline
    from phenocel.schemas import CONTEXT_LINEAGE_MAP

    if context_id not in ("tahoe_solid", "k562_aligned"):
        raise ValueError(f"Unsupported context_id {context_id!r}")

    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    decoders = assets["decoders"]
    mean_deltas = assets["mean_deltas"]

    alignment = build_gene_alignment_map(k562_ds.genes, tahoe_ds.genes)
    tahoe_cells = select_control_cell_indices(
        tahoe_ds, n_repeats, strategy=cell_strategy  # type: ignore[arg-type]
    )
    k562_cells = select_control_cell_indices(
        k562_ds, n_repeats, strategy=cell_strategy  # type: ignore[arg-type]
    )

    records_by_pid = _load_shard_records_for_context(shards_dir, context_id)

    # Precompute native control & baseline arrays per cell index.
    if context_id == "tahoe_solid":
        context_genes = list(tahoe_ds.genes)
        drug_ctrl_by_cell = {c: tahoe_ds.expression_matrix[c] for c in tahoe_cells}
        drug_base_by_cell = {
            c: compute_mean_shift_baseline(
                tahoe_ds.expression_matrix[c], tahoe_ds.genes, mean_deltas["tahoe"]
            )
            for c in tahoe_cells
        }
        drug_proj_idx: np.ndarray | None = None
        crispr_ctrl_by_cell: dict[int, np.ndarray] = {}
        crispr_base_by_cell: dict[int, np.ndarray] = {}
        crispr_proj_idx: np.ndarray | None = None
        active_crispr_rows: Sequence[Mapping[str, Any]] = ()
        used_cell_indices = list(tahoe_cells)
        decoders_used = ["tahoe"]
    else:
        context_genes = list(alignment.shared_genes)
        drug_ctrl_by_cell = {
            c: renormalize_k562_to_tahoe(
                k562_ds.expression_matrix[c], k562_ds.genes, tahoe_ds.genes, alignment=alignment
            )
            for c in k562_cells
        }
        drug_base_by_cell = {
            c: compute_mean_shift_baseline(
                drug_ctrl_by_cell[c], tahoe_ds.genes, mean_deltas["tahoe"]
            )
            for c in k562_cells
        }
        drug_proj_idx = alignment.dst_indices
        crispr_ctrl_by_cell = {c: k562_ds.expression_matrix[c] for c in k562_cells}
        crispr_base_by_cell = {
            c: compute_mean_shift_baseline(
                k562_ds.expression_matrix[c], k562_ds.genes, mean_deltas["k562"]
            )
            for c in k562_cells
        }
        crispr_proj_idx = alignment.src_indices
        active_crispr_rows = crispr_rows
        used_cell_indices = list(k562_cells)
        decoders_used = ["tahoe", "k562"]

    n_drugs = len(drugs_rows)
    n_crispr = len(active_crispr_rows)
    m = n_drugs + n_crispr
    g = len(context_genes)

    stage2_mat = np.empty((m, g), dtype=np.float16)
    csr_indptr = np.zeros(m + 1, dtype=np.int64)
    csr_cols_chunks: list[np.ndarray] = []
    csr_vals_chunks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []
    missing_pids: list[str] = []

    row_idx = 0
    for drug in drugs_rows:
        pid = str(drug["perturbation_id"])
        reps = records_by_pid.get(pid, [])
        if not reps and not allow_missing_perturbations:
            missing_pids.append(pid)
            continue
        rec_out = reconstruct_perturbation_vectors(
            reps,
            native_genes=tahoe_ds.genes,
            context_genes=context_genes,
            native_to_context_indices=drug_proj_idx,
            decoder=decoders["tahoe"],
            ctrl_by_cell=drug_ctrl_by_cell,
            baseline_by_cell=drug_base_by_cell,
        )
        stage2_mat[row_idx] = rec_out["stage2_lfc_f16"]
        csr_cols_chunks.append(rec_out["stage1_cols"])
        csr_vals_chunks.append(rec_out["stage1_vals"])
        csr_indptr[row_idx + 1] = csr_indptr[row_idx] + rec_out["stage1_nnz"]

        meta_rows.append(
            {
                "row_index": row_idx,
                "perturbation_id": pid,
                "name": str(drug["drug_name"]).strip(),
                "benchmark_alias": drug.get("benchmark_alias"),
                "modality": "small_molecule",
                "smiles_canonical": str(drug["smiles_canonical"]).strip(),
                "inchikey": str(drug["inchikey"]).strip(),
                "concentration_um": float(concentration_um),
                "gene_target": None,
                "moa": drug.get("moa"),
                "moa_list": list(drug.get("moa_list") or []),
                "clinical_phase": drug.get("clinical_phase"),
                "inclusion_tier": str(drug.get("inclusion_tier") or "core_clinical"),
                "known_targets": list(drug.get("known_targets") or []),
                "merged_synonyms": list(drug.get("merged_synonyms") or []),
                "decoder_used": "tahoe",
                "n_valid_repeats": int(rec_out["n_valid_repeats"]),
                "stage1_nnz": int(rec_out["stage1_nnz"]),
                "stage1_mean_directional_stability": float(
                    rec_out["stage1_mean_directional_stability"]
                ),
                "promiscuity_score": 0.0,
                "viability_stress_score": 0.0,
                "viability_stress_raw_cosine": 0.0,
                "stress_genes_triggered": [],
                "l2_offtarget_norm": 0.0,
                "stage2_l2_norm": 0.0,
            }
        )
        row_idx += 1

    for gene_row in active_crispr_rows:
        pid = str(gene_row["perturbation_id"])
        gene_sym = str(gene_row["gene_symbol"]).strip().upper()
        reps = records_by_pid.get(pid, [])
        if not reps and not allow_missing_perturbations:
            missing_pids.append(pid)
            continue
        rec_out = reconstruct_perturbation_vectors(
            reps,
            native_genes=k562_ds.genes,
            context_genes=context_genes,
            native_to_context_indices=crispr_proj_idx,
            decoder=decoders["k562"],
            ctrl_by_cell=crispr_ctrl_by_cell,
            baseline_by_cell=crispr_base_by_cell,
        )
        stage2_mat[row_idx] = rec_out["stage2_lfc_f16"]
        csr_cols_chunks.append(rec_out["stage1_cols"])
        csr_vals_chunks.append(rec_out["stage1_vals"])
        csr_indptr[row_idx + 1] = csr_indptr[row_idx] + rec_out["stage1_nnz"]

        tier = (
            "benchmark2_positive"
            if bool(gene_row.get("is_benchmark2_positive"))
            else "curated_crispr"
        )
        meta_rows.append(
            {
                "row_index": row_idx,
                "perturbation_id": pid,
                "name": gene_sym,
                "benchmark_alias": None,
                "modality": "crispr_knockdown",
                "smiles_canonical": None,
                "inchikey": None,
                "concentration_um": None,
                "gene_target": gene_sym,
                "moa": None,
                "moa_list": [],
                "clinical_phase": None,
                "inclusion_tier": tier,
                "known_targets": [gene_sym],
                "merged_synonyms": [],
                "decoder_used": "k562",
                "n_valid_repeats": int(rec_out["n_valid_repeats"]),
                "stage1_nnz": int(rec_out["stage1_nnz"]),
                "stage1_mean_directional_stability": float(
                    rec_out["stage1_mean_directional_stability"]
                ),
                "promiscuity_score": 0.0,
                "viability_stress_score": 0.0,
                "viability_stress_raw_cosine": 0.0,
                "stress_genes_triggered": [],
                "l2_offtarget_norm": 0.0,
                "stage2_l2_norm": 0.0,
            }
        )
        row_idx += 1

    if missing_pids:
        raise RuntimeError(
            f"Context {context_id!r} is missing valid generation records for "
            f"{len(missing_pids)} perturbations (first 10: {missing_pids[:10]})"
        )

    csr_indices = (
        np.concatenate(csr_cols_chunks) if csr_cols_chunks else np.empty(0, dtype=np.int32)
    )
    csr_data = np.concatenate(csr_vals_chunks) if csr_vals_chunks else np.empty(0, dtype=np.float32)
    stage1_csr = sparse.csr_matrix((csr_data, csr_indices, csr_indptr), shape=(m, g))

    output_dir.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(output_dir / "stage1_ranks.npz", stage1_csr)
    np.save(output_dir / "stage2_lfc.npy", stage2_mat)

    schema = get_metadata_parquet_schema()
    arrays = [
        pa.array([r[field.name] for r in meta_rows], type=field.type) for field in schema
    ]
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, output_dir / "metadata.parquet", compression="zstd", store_schema=True)

    manifest: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "context_id": context_id,
        "cell_lineage": CONTEXT_LINEAGE_MAP[context_id],  # type: ignore[index]
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization": "bf16",
        "serving_engine": SERVING_ENGINE,
        "n_perturbations": int(m),
        "n_drugs": int(n_drugs),
        "n_crispr": int(n_crispr),
        "n_genes": int(g),
        "gene_vocab": context_genes,
        "concentration_um": float(concentration_um),
        "n_repeats": int(n_repeats),
        "max_new_tokens": int(MAX_NEW_TOKENS),
        "max_model_len": int(MAX_MODEL_LEN),
        "sampling_params": {
            "temperature": SAMPLING_TEMPERATURE,
            "top_p": SAMPLING_TOP_P,
            "top_k": SAMPLING_TOP_K,
        },
        "control_cell_strategy": cell_strategy,
        "control_cell_indices": used_cell_indices,
        "umi_scale": {
            "tahoe_target_umi": TAHOE_TARGET_UMI,
            "k562_native_umi": K562_NATIVE_UMI,
            "context_drug_umi": TAHOE_TARGET_UMI,
        },
        "decoders_used": decoders_used,
        "stage1_dtype": "float32",
        "stage2_dtype": "float16",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "sha256_map": {},
        "file_sizes_bytes": {},
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Free dense buffers before running all-vs-all null calibration.
    del stage1_csr, stage2_mat, table, arrays
    gc.collect()

    bnd = _import_build_null_distributions()
    null_summary = bnd.build_null_distributions_for_context(
        output_dir, top_ns=(100, 150), eps=1e-8
    )
    return dict(null_summary)


def build_all_indices_cpu(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    shards_dir: Path = DEFAULT_WORK_DIR / "shards",
    indices_root: Path = DEFAULT_INDICES_ROOT,
    artifacts_dir: Path | None = None,
    contexts: Sequence[str] = ("tahoe_solid", "k562_aligned"),
    cell_strategy: str = DEFAULT_CELL_STRATEGY,
    n_repeats: int = N_REPEATS,
    concentration_um: float = CONCENTRATION_UM,
    allow_missing_perturbations: bool = False,
) -> dict[str, Any]:
    """Run CPU Stage 2 + null calibration for requested contexts."""
    drugs_rows, crispr_rows = _read_catalog_rows(catalog_dir)
    assets = load_cellgemma_assets(artifacts_dir=artifacts_dir)

    results: dict[str, Any] = {}
    for ctx_id in contexts:
        ctx_dir = indices_root / ctx_id
        results[ctx_id] = build_context_index_cpu(
            context_id=ctx_id,
            drugs_rows=drugs_rows,
            crispr_rows=crispr_rows,
            shards_dir=shards_dir,
            output_dir=ctx_dir,
            assets=assets,
            cell_strategy=cell_strategy,
            n_repeats=n_repeats,
            concentration_um=concentration_um,
            allow_missing_perturbations=allow_missing_perturbations,
        )
    return {"indices_root": str(indices_root), "contexts": results}


# ---------------------------------------------------------------------------
# CPU Stage 6: --stage verify (Zero-psutil cold load, RAM, SHA-256, schema)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_process_rss_bytes() -> int:
    """Measure current process resident memory in bytes using ONLY Python stdlib (zero psutil)."""
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        h_proc = kernel32.GetCurrentProcess()
        ok = False
        try:
            psapi_fn = ctypes.windll.psapi.GetProcessMemoryInfo  # type: ignore[attr-defined]
            psapi_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            psapi_fn.restype = ctypes.c_int
            ok = bool(psapi_fn(h_proc, ctypes.byref(counters), counters.cb))
        except Exception:
            ok = False
        if not ok:
            try:
                k32_fn = kernel32.K32GetProcessMemoryInfo
                k32_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                k32_fn.restype = ctypes.c_int
                ok = bool(k32_fn(h_proc, ctypes.byref(counters), counters.cb))
            except Exception:
                ok = False
        return int(counters.WorkingSetSize) if ok else 0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    # macOS reports ru_maxrss in bytes; Linux/BSD report KiB.
    multiplier = 1 if sys.platform == "darwin" else 1024
    return int(usage.ru_maxrss) * multiplier


def _check_positive_controls(
    context_id: str,
    meta_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    drug_keys: dict[str, Mapping[str, Any]] = {}
    crispr_keys: dict[str, Mapping[str, Any]] = {}
    for row in meta_rows:
        mod = str(row["modality"])
        if mod == "small_molecule":
            drug_keys[str(row["name"]).strip().lower()] = row
            alias = row.get("benchmark_alias")
            if isinstance(alias, str) and alias.strip():
                drug_keys[alias.strip().lower()] = row
            for syn in row.get("merged_synonyms") or []:
                drug_keys.setdefault(str(syn).strip().lower(), row)
        elif mod == "crispr_knockdown":
            crispr_keys[str(row["name"]).strip().upper()] = row

    missing: dict[str, list[str]] = {}
    empty_signal: list[str] = []

    def _audit_drug_panel(panel_name: str, panel: Mapping[str, str]) -> tuple[int, int]:
        miss: list[str] = []
        for display, broad_key in panel.items():
            matched = drug_keys.get(broad_key.lower()) or drug_keys.get(display.lower())
            if matched is None:
                miss.append(display)
            elif int(matched["n_valid_repeats"]) < 1 or int(matched["stage1_nnz"]) <= 0:
                empty_signal.append(f"{panel_name}:{display}")
        if miss:
            missing[panel_name] = miss
        return len(panel) - len(miss), len(panel)

    counts: dict[str, str] = {}
    b2_hit, b2_tot = _audit_drug_panel("benchmark2_drugs", BENCHMARK2_K562_DRUGS)
    counts["benchmark2_drugs"] = f"{b2_hit}/{b2_tot}"
    s1b_hit, s1b_tot = _audit_drug_panel("s1b_pilot_drugs", S1B_PILOT_DRUGS)
    counts["s1b_pilot_drugs"] = f"{s1b_hit}/{s1b_tot}"

    if context_id == "tahoe_solid":
        egfr_hit, egfr_tot = _audit_drug_panel("tahoe_egfr_smoke", TAHOE_EGFR_SMOKE_DRUGS)
        counts["tahoe_egfr_smoke"] = f"{egfr_hit}/{egfr_tot}"
    else:
        miss_genes: list[str] = []
        for gene in BENCHMARK2_K562_CRISPR_GENES:
            matched = crispr_keys.get(gene)
            if matched is None:
                miss_genes.append(gene)
            elif int(matched["n_valid_repeats"]) < 1 or int(matched["stage1_nnz"]) <= 0:
                empty_signal.append(f"benchmark2_crispr:{gene}")
        if miss_genes:
            missing["benchmark2_crispr"] = miss_genes
        counts["benchmark2_crispr"] = (
            f"{len(BENCHMARK2_K562_CRISPR_GENES) - len(miss_genes)}/"
            f"{len(BENCHMARK2_K562_CRISPR_GENES)}"
        )

    return {
        "passed": (len(missing) == 0 and len(empty_signal) == 0),
        "counts": counts,
        "missing": missing,
        "empty_signal": empty_signal,
    }


def verify_context_index(
    context_dir: Path,
    *,
    max_cold_load_s: float = 2.0,
    max_ram_mb: float = 150.0,
    check_positive_controls: bool = True,
) -> dict[str, Any]:
    """Cold-load and verify a PhenoCel context index strictly without ``psutil``."""
    import pyarrow.parquet as pq
    from scipy import sparse

    from phenocel.schemas import MatchResult, ProvenanceBlock, ToxicityAlert

    ctx_dir = Path(context_dir)
    required_files = (
        "manifest.json",
        "metadata.parquet",
        "stage1_ranks.npz",
        "stage2_lfc.npy",
        "null_distributions.npz",
    )
    for fname in required_files:
        if not (ctx_dir / fname).is_file():
            raise FileNotFoundError(f"Missing required index artifact: {ctx_dir / fname}")

    gc.collect()
    rss_before = get_process_rss_bytes()
    t0 = time.perf_counter()

    manifest = json.loads((ctx_dir / "manifest.json").read_text(encoding="utf-8"))
    meta_table = pq.read_table(ctx_dir / "metadata.parquet")
    stage1_csr = sparse.load_npz(ctx_dir / "stage1_ranks.npz").tocsr()
    stage2_mmap = np.load(ctx_dir / "stage2_lfc.npy", mmap_mode="r")
    with np.load(ctx_dir / "null_distributions.npz") as null_npz:
        null_arrays: dict[str, np.ndarray] = {k: null_npz[k] for k in null_npz.files}

    cold_load_s = time.perf_counter() - t0
    rss_after = get_process_rss_bytes()

    context_id = str(manifest["context_id"])
    m = int(manifest["n_perturbations"])
    g = int(manifest["n_genes"])

    # Exact in-memory buffer accounting (stage2_lfc.npy is mmap'd, reported separately too).
    stage1_bytes = (
        int(stage1_csr.data.nbytes)
        + int(stage1_csr.indices.nbytes)
        + int(stage1_csr.indptr.nbytes)
    )
    null_bytes = sum(int(arr.nbytes) for arr in null_arrays.values())
    metadata_bytes = int(meta_table.nbytes)
    manifest_bytes = int((ctx_dir / "manifest.json").stat().st_size)
    in_memory_bytes = stage1_bytes + null_bytes + metadata_bytes + manifest_bytes
    stage2_file_bytes = int((ctx_dir / "stage2_lfc.npy").stat().st_size)

    in_memory_mb = in_memory_bytes / (1024.0**2)
    rss_delta_mb = max(0.0, float(rss_after - rss_before) / (1024.0**2))
    cold_load_pass = cold_load_s < float(max_cold_load_s)
    ram_budget_pass = (in_memory_mb <= float(max_ram_mb)) and (rss_delta_mb <= float(max_ram_mb))

    # SHA-256 verification against manifest.json.
    sha256_expected: Mapping[str, str] = manifest.get("sha256_map") or {}
    sha256_mismatches: list[str] = []
    sha256_verified: dict[str, str] = {}
    data_fnames = (
        "metadata.parquet",
        "stage1_ranks.npz",
        "stage2_lfc.npy",
        "null_distributions.npz",
    )
    for fname in data_fnames:
        actual = _sha256_file(ctx_dir / fname)
        sha256_verified[fname] = actual
        if sha256_expected.get(fname) != actual:
            sha256_mismatches.append(fname)

    # Shape, dtype, and 0 NaN/Inf verification (chunkwise over stage2 mmap to keep RAM low).
    errors: list[str] = []
    if meta_table.num_rows != m:
        errors.append(f"metadata rows {meta_table.num_rows} != manifest n_perturbations {m}")
    if stage1_csr.shape != (m, g):
        errors.append(f"stage1_ranks shape {stage1_csr.shape} != ({m}, {g})")
    if stage2_mmap.shape != (m, g) or stage2_mmap.dtype != np.float16:
        errors.append(
            f"stage2_lfc shape/dtype ({stage2_mmap.shape}, {stage2_mmap.dtype}) "
            f"!= (({m}, {g}), float16)"
        )
    if stage1_csr.nnz > 0 and not bool(np.all(np.isfinite(stage1_csr.data))):
        errors.append("stage1_ranks.npz contains NaN/Inf")

    stage2_nonfinite = 0
    for start in range(0, m, 256):
        block = stage2_mmap[start : min(m, start + 256)]
        stage2_nonfinite += int(np.count_nonzero(~np.isfinite(block)))
    if stage2_nonfinite > 0:
        errors.append(f"stage2_lfc.npy contains {stage2_nonfinite} NaN/Inf values")

    for k, arr in null_arrays.items():
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.all(np.isfinite(arr))):
            errors.append(f"null_distributions.npz[{k!r}] contains NaN/Inf")

    # 25-column metadata.parquet & 1:1 MatchResult contract check.
    expected_schema = get_metadata_parquet_schema()
    missing_cols = [
        f.name for f in expected_schema if f.name not in meta_table.column_names
    ]
    if missing_cols:
        errors.append(f"metadata.parquet missing columns: {missing_cols}")

    meta_rows = meta_table.to_pylist()
    row_indices = [int(r["row_index"]) for r in meta_rows]
    if row_indices != list(range(m)):
        errors.append("metadata.parquet row_index is not contiguous 0..M-1")

    seen_pids: set[str] = set()
    sample_by_modality: dict[str, Mapping[str, Any]] = {}
    for row in meta_rows:
        pid = str(row["perturbation_id"]).strip()
        name = str(row["name"]).strip()
        mod = str(row["modality"])
        if not pid or pid in seen_pids:
            errors.append(f"Invalid or duplicate perturbation_id: {pid!r}")
            break
        seen_pids.add(pid)
        if not name:
            errors.append(f"Blank name for perturbation_id={pid!r}")
            break
        conc = row["concentration_um"]
        if mod == "small_molecule":
            if conc is None or abs(float(conc) - CONCENTRATION_UM) > 1e-9:
                errors.append(f"Drug {pid!r} concentration_um={conc!r} != {CONCENTRATION_UM}")
                break
        elif mod == "crispr_knockdown" and conc is not None:
            errors.append(f"CRISPRi {pid!r} concentration_um={conc!r} must be None")
            break
        prom = float(row["promiscuity_score"])
        if not math.isfinite(prom) or not (0.0 <= prom <= 1.0):
            errors.append(f"promiscuity_score out of [0, 1] for {pid!r}: {prom!r}")
            break
        for num_col in (
            "viability_stress_score",
            "viability_stress_raw_cosine",
            "l2_offtarget_norm",
            "stage2_l2_norm",
            "stage1_mean_directional_stability",
        ):
            val = float(row[num_col])
            if not math.isfinite(val):
                errors.append(f"Non-finite {num_col} for {pid!r}")
                break
        sample_by_modality.setdefault(mod, row)

    # Validate 1:1 Pydantic v2 MatchResult construction across every modality present.
    validated_modalities: list[str] = []
    for mod, row in sample_by_modality.items():
        v_score = float(row["viability_stress_score"])
        severity = "high" if v_score > 3.0 else ("moderate" if v_score > 2.0 else "none")
        prov = ProvenanceBlock(
            model_id=str(manifest["model_id"]),
            model_revision=str(manifest["model_revision"]),
            context_id=context_id,  # type: ignore[arg-type]
            decoder_name=str(row["decoder_used"]),  # type: ignore[arg-type]
            backend_type="null",
            quantization="bf16",
            domain_status="in_distribution",
            index_version=str(manifest["index_version"]),
            concentration_um=row["concentration_um"],
            n_repeats=max(1, int(row["n_valid_repeats"])),
        )
        tox = ToxicityAlert(
            viability_stress_score=v_score,
            severity=severity,  # type: ignore[arg-type]
            is_pan_toxic_confounder=(severity == "high"),
            stress_genes_triggered=list(row["stress_genes_triggered"]),
            advisory_note="Automated index verification sanity check.",
        )
        MatchResult(
            perturbation_id=str(row["perturbation_id"]),
            name=str(row["name"]),
            modality=mod,  # type: ignore[arg-type]
            context_id=context_id,  # type: ignore[arg-type]
            concentration_um=row["concentration_um"],
            stage1_xsum=0.0,
            stage1_xcos=0.0,
            stage2_xsum=0.0,
            stage2_xcos=0.0,
            stage2_spearman=0.0,
            tau_score=0.0,
            promiscuity_score=float(row["promiscuity_score"]),
            viability_stress_score=v_score,
            target_specificity_score=None,
            toxicity_alert=tox,
            moa=row["moa"],
            clinical_phase=row["clinical_phase"],
            known_targets=list(row["known_targets"]),
            matched_genes_up=[],
            matched_genes_down=[],
            provenance=prov,
        )
        validated_modalities.append(mod)

    pos_audit = (
        _check_positive_controls(context_id, meta_rows)
        if check_positive_controls
        else {"passed": True, "skipped": True}
    )
    if check_positive_controls and not pos_audit["passed"]:
        errors.append(
            f"Positive controls audit failed: missing={pos_audit.get('missing')}, "
            f"empty_signal={pos_audit.get('empty_signal')}"
        )

    # Release mmap handle cleanly on Windows.
    del stage2_mmap, stage1_csr, null_arrays, meta_table
    gc.collect()

    all_passed = (
        cold_load_pass
        and ram_budget_pass
        and len(sha256_mismatches) == 0
        and len(errors) == 0
    )
    return {
        "context_id": context_id,
        "context_dir": str(ctx_dir),
        "passed": bool(all_passed),
        "n_perturbations": m,
        "n_genes": g,
        "cold_load_seconds": float(cold_load_s),
        "cold_load_budget_seconds": float(max_cold_load_s),
        "cold_load_pass": bool(cold_load_pass),
        "in_memory_mb": float(in_memory_mb),
        "stage2_mmap_file_mb": float(stage2_file_bytes / (1024.0**2)),
        "rss_before_mb": float(rss_before / (1024.0**2)),
        "rss_after_mb": float(rss_after / (1024.0**2)),
        "rss_delta_mb": float(rss_delta_mb),
        "ram_budget_mb": float(max_ram_mb),
        "ram_budget_pass": bool(ram_budget_pass),
        "sha256_verified": sha256_verified,
        "sha256_mismatches": sha256_mismatches,
        "validated_match_result_modalities": sorted(validated_modalities),
        "positive_controls": pos_audit,
        "errors": errors,
    }


def audit_downloaded_shards(
    shards_dir: Path,
    *,
    contexts: Sequence[str] = ("tahoe_solid", "k562_aligned"),
) -> dict[str, Any]:
    """Compute exact full-corpus token-quality and GPU telemetry across downloaded shard JSONLs."""
    by_context: dict[str, dict[str, Any]] = {}
    tot_rec = tot_ok = tot_err = tot_gen_toks = 0
    tot_gpu_s = 0.0
    tot_sv = tot_tv = tot_hv = tot_ht = tot_late = 0

    for ctx_id in contexts:
        ctx_dir = shards_dir / ctx_id
        c_ok = c_err = c_gen_toks = 0
        c_gpu_s = 0.0
        c_sv = c_tv = c_hv = c_ht = c_late = 0
        seen_ok_shas: set[str] = set()
        if ctx_dir.is_dir():
            for jf in sorted(ctx_dir.glob("shard_*.jsonl")):
                if jf.name.endswith("_skipped.jsonl"):
                    continue
                for rec in _load_jsonl(jf):
                    if rec.get("error") is not None:
                        c_err += 1
                        continue
                    sha = rec.get("prompt_sha256")
                    if isinstance(sha, str) and sha:
                        if sha in seen_ok_shas:
                            continue
                        seen_ok_shas.add(sha)
                    c_ok += 1
                    c_gen_toks += int(rec.get("generated_token_count", 0))
                    c_gpu_s += float(rec.get("latency_sec", 0.0))
                    sv, tv, hv, ht, late = _count_syntax_tokens(str(rec.get("raw_text", "")))
                    c_sv += sv
                    c_tv += tv
                    c_hv += hv
                    c_ht += ht
                    if late:
                        c_late += 1
            for sf in sorted(ctx_dir.glob("shard_*_skipped.jsonl")):
                c_err += len(_load_jsonl(sf))

        c_rec = c_ok + c_err
        by_context[ctx_id] = {
            "n_records": int(c_rec),
            "n_errors": int(c_err),
            "total_generated_tokens": int(c_gen_toks),
            "total_generation_gpu_seconds": float(c_gpu_s),
            "effective_tokens_per_s": float(c_gen_toks) / c_gpu_s if c_gpu_s > 0.0 else 0.0,
            "effective_perturbations_per_min": (
                (float(c_ok) / float(N_REPEATS)) / (c_gpu_s / 60.0) if c_gpu_s > 0.0 else 0.0
            ),
            "head500_malformed_token_rate": (
                1.0 - (float(c_hv) / float(c_ht)) if c_ht > 0 else 0.0
            ),
            "malformed_token_rate": (
                1.0 - (float(c_sv) / float(c_tv)) if c_tv > 0 else 0.0
            ),
            "n_head_valid_tokens": int(c_hv),
            "n_head_total_tokens": int(c_ht),
            "n_syntax_valid_tokens": int(c_sv),
            "n_total_tokens": int(c_tv),
            "n_late_tail_loop_seqs": int(c_late),
        }
        tot_rec += c_rec
        tot_ok += c_ok
        tot_err += c_err
        tot_gen_toks += c_gen_toks
        tot_gpu_s += c_gpu_s
        tot_sv += c_sv
        tot_tv += c_tv
        tot_hv += c_hv
        tot_ht += c_ht
        tot_late += c_late

    return {
        "by_context": by_context,
        "overall": {
            "n_records": int(tot_rec),
            "n_errors": int(tot_err),
            "total_generated_tokens": int(tot_gen_toks),
            "total_generation_gpu_seconds": float(tot_gpu_s),
            "effective_tokens_per_s": float(tot_gen_toks) / tot_gpu_s if tot_gpu_s > 0.0 else 0.0,
            "effective_perturbations_per_min": (
                (float(tot_ok) / float(N_REPEATS)) / (tot_gpu_s / 60.0)
                if tot_gpu_s > 0.0
                else 0.0
            ),
            "head500_malformed_token_rate": (
                1.0 - (float(tot_hv) / float(tot_ht)) if tot_ht > 0 else 0.0
            ),
            "malformed_token_rate": (
                1.0 - (float(tot_sv) / float(tot_tv)) if tot_tv > 0 else 0.0
            ),
            "n_head_valid_tokens": int(tot_hv),
            "n_head_total_tokens": int(tot_ht),
            "n_syntax_valid_tokens": int(tot_sv),
            "n_total_tokens": int(tot_tv),
            "n_late_tail_loop_seqs": int(tot_late),
        },
    }


def verify_all_indices(
    indices_root: Path = DEFAULT_INDICES_ROOT,
    *,
    summary_output: Path | None = DEFAULT_VERIFY_SUMMARY,
    work_dir: Path = DEFAULT_WORK_DIR,
    contexts: Sequence[str] = ("tahoe_solid", "k562_aligned"),
    max_cold_load_s: float = 2.0,
    max_ram_mb: float = 150.0,
    check_positive_controls: bool = True,
) -> dict[str, Any]:
    """Verify all contexts under ``indices_root`` and write summary JSON."""
    ctx_reports: dict[str, dict[str, Any]] = {}
    all_passed = True
    for ctx_id in contexts:
        rep = verify_context_index(
            indices_root / ctx_id,
            max_cold_load_s=max_cold_load_s,
            max_ram_mb=max_ram_mb,
            check_positive_controls=check_positive_controls,
        )
        ctx_reports[ctx_id] = rep
        if not rep["passed"]:
            all_passed = False

    payload: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "serving_engine": SERVING_ENGINE,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "all_passed": bool(all_passed),
        "contexts": ctx_reports,
    }

    # Attach pilot & generation summaries when present in work_dir for full auditability.
    for opt_name, key in (
        ("plan_summary.json", "plan_summary"),
        ("pilot_summary.json", "pilot_summary"),
        ("generation_summary.json", "generation_summary"),
    ):
        opt_path = work_dir / opt_name
        if opt_path.is_file():
            payload[key] = json.loads(opt_path.read_text(encoding="utf-8"))

    shards_dir = work_dir / "shards"
    if shards_dir.is_dir():
        payload["shard_quality_audit"] = audit_downloaded_shards(shards_dir, contexts=contexts)

    if summary_output is not None:
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary_output.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return payload


# ---------------------------------------------------------------------------
# CPU Stage 7: --stage publish (explicit opt-in HF Datasets publisher)
# ---------------------------------------------------------------------------


def generate_dataset_card(
    verification_summary: Mapping[str, Any],
    *,
    repo_id: str,
    index_version: str = INDEX_VERSION,
) -> str:
    """Generate an Apache 2.0 Hugging Face Dataset Card ``README.md``."""
    lines = [
        "---",
        "license: apache-2.0",
        "pretty_name: PhenoCel Reference Perturbation Indices",
        "tags:",
        "- biology",
        "- pharmacotranscriptomics",
        "- single-cell",
        "- cellgemma",
        "- phenocel",
        "---",
        "",
        f"# PhenoCel Reference Indices (`{index_version}`)",
        "",
        f"Precomputed dual-space perturbation reference indices for **PhenoCel** (`{repo_id}`), "
        f"generated from [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) "
        f"(revision `{MODEL_REVISION}`, `bfloat16`, `{SERVING_ENGINE}`).",
        "",
        "> **Research-Use-Only Notice:** These artifacts contain *in silico* computational "
        "predictions (~49% biological signal ceiling) intended solely for research hypothesis "
        "generation and NOT for clinical diagnosis or medical decision-making.",
        "",
        "## Contexts Included",
        "",
        "| Context | Perturbations | Genes | Concentration | Repeats | Cold-load | RAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ctx_id, rep in verification_summary["contexts"].items():
        lines.append(
            f"| `{ctx_id}` | {rep['n_perturbations']:,} | {rep['n_genes']:,} | "
            f"`{CONCENTRATION_UM} uM` (drugs) | `{N_REPEATS}` | "
            f"{rep['cold_load_seconds']:.3f} s | {rep['in_memory_mb']:.2f} MB |"
        )
    lines.extend(["", "## Artifact SHA-256 Digests", ""])
    for ctx_id, rep in verification_summary["contexts"].items():
        lines.append(f"### `{index_version}/{ctx_id}/`")
        lines.append("")
        for fname, digest in sorted(rep["sha256_verified"].items()):
            lines.append(f"- `{fname}`: `{digest}`")
        lines.append("")
    lines.extend(
        [
            "## Links",
            "",
            "- Repository: https://github.com/blaasshhh/phenocel",
            "- Interactive Zero-GPU Space: "
            "https://huggingface.co/spaces/blaasshhh/phenocel-spatial-atlas",
            "- Python package (PyPI): https://pypi.org/project/phenocel/",
            "",
            "## License & Attribution",
            "",
            "- License: Apache 2.0",
            f"- Foundation model: `{MODEL_ID}` @ `{MODEL_REVISION}` (Apache 2.0)",
            "- Small-molecule catalog: Broad Drug Repurposing Hub (`20200324`)",
            "- CRISPRi cancer target catalog: Open Targets (`MONDO_0004992`) + Broad Hub targets",
            "",
        ]
    )
    return "\n".join(lines)


def publish_to_hf_datasets(
    indices_root: Path = DEFAULT_INDICES_ROOT,
    *,
    repo_id: str,
    index_version: str = INDEX_VERSION,
    token: str | None = None,
    private: bool = False,
    contexts: Sequence[str] = ("tahoe_solid", "k562_aligned"),
    check_positive_controls: bool = True,
    api: Any = None,
    download_fn: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Explicitly publish verified indices to Hugging Face Datasets with clean download check."""
    cleaned_repo = repo_id.strip()
    if not cleaned_repo or "/" not in cleaned_repo:
        raise ValueError(
            f"--repo-id must be a valid 'owner/dataset-name' identifier (got {repo_id!r})"
        )

    resolved_token = token or os.environ.get("HF_TOKEN")
    if resolved_token is None and api is None:
        from huggingface_hub import get_token

        resolved_token = get_token()
    if not resolved_token and api is None:
        raise RuntimeError(
            "Hugging Face authentication token not found. Set HF_TOKEN or run `hf auth login` "
            "before invoking `--stage publish`."
        )

    verification = verify_all_indices(
        indices_root,
        summary_output=None,
        contexts=contexts,
        check_positive_controls=check_positive_controls,
    )
    if not verification["all_passed"]:
        raise RuntimeError(
            f"Refusing to publish: index verification failed: {json.dumps(verification, indent=2)}"
        )

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=resolved_token)
    if download_fn is None:
        from huggingface_hub import hf_hub_download

        download_fn = hf_hub_download

    api.create_repo(
        repo_id=cleaned_repo,
        repo_type="dataset",
        exist_ok=True,
        private=private,
    )
    expected_files = (
        "manifest.json",
        "metadata.parquet",
        "stage1_ranks.npz",
        "stage2_lfc.npy",
        "null_distributions.npz",
    )
    allow_patterns = [f"{ctx_id}/{fname}" for ctx_id in contexts for fname in expected_files]
    api.upload_folder(
        repo_id=cleaned_repo,
        repo_type="dataset",
        folder_path=str(indices_root),
        path_in_repo=index_version,
        allow_patterns=allow_patterns,
        commit_message=f"Publish PhenoCel indices {index_version}",
    )

    readme_text = generate_dataset_card(
        verification, repo_id=cleaned_repo, index_version=index_version
    )
    with tempfile.TemporaryDirectory(prefix="phenocel_publish_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        readme_path = tmp_dir / "README.md"
        readme_path.write_text(readme_text, encoding="utf-8", newline="\n")
        api.upload_file(
            path_or_fileobj=str(readme_path),
            path_in_repo="README.md",
            repo_id=cleaned_repo,
            repo_type="dataset",
            commit_message=f"Add Apache 2.0 Dataset Card for {index_version}",
        )
        api.create_tag(
            repo_id=cleaned_repo,
            repo_type="dataset",
            tag=index_version,
            exist_ok=True,
        )

        # Verify clean temporary-directory download SHA-256 parity.
        dl_dir = tmp_dir / "verify_download"
        dl_dir.mkdir(parents=True, exist_ok=True)
        verified_downloads: dict[str, dict[str, str]] = {}
        for ctx_id in contexts:
            local_ctx = indices_root / ctx_id
            ctx_hashes: dict[str, str] = {}
            for fname in (
                "manifest.json",
                "metadata.parquet",
                "stage1_ranks.npz",
                "stage2_lfc.npy",
                "null_distributions.npz",
            ):
                local_sha = _sha256_file(local_ctx / fname)
                remote_path = download_fn(
                    repo_id=cleaned_repo,
                    repo_type="dataset",
                    revision=index_version,
                    filename=f"{index_version}/{ctx_id}/{fname}",
                    local_dir=str(dl_dir),
                    token=resolved_token,
                )
                remote_sha = _sha256_file(Path(remote_path))
                if remote_sha != local_sha:
                    raise RuntimeError(
                        f"Post-publish SHA-256 mismatch for {index_version}/{ctx_id}/{fname}: "
                        f"local={local_sha}, remote={remote_sha}"
                    )
                ctx_hashes[fname] = remote_sha
            verified_downloads[ctx_id] = ctx_hashes

    return {
        "repo_id": cleaned_repo,
        "index_version": index_version,
        "private": bool(private),
        "contexts": list(contexts),
        "verified_downloads": verified_downloads,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


# ---------------------------------------------------------------------------
# Modal App, Volumes, and VLLMBatchWorker (guarded import; modal==1.7.0 safe)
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
    app = modal.App("phenocel-s2b-index")
    # Isolated GPU worker App pinned to verified Gate 1 vLLM stack.
    batch_app = modal.App("phenocel-s2b-vllm-batch")

    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm==0.34.0",
            "transformers==5.22.2",
            "huggingface-hub==2.5.0",
        )
        .env(_HF_CONTAINER_ENV)
    )

    @batch_app.cls(
        image=vllm_image,
        gpu=DEFAULT_GPU,
        max_containers=DEFAULT_MAX_WORKERS,
        timeout=14400,
        startup_timeout=900,
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    class VLLMBatchWorker:
        """Warm-container ``vllm==0.34.0`` batch worker for ``google/cellgemma-e4b``.

        NOTE: ``modal==1.7.0`` ``modal.parameter()`` ONLY supports
        ``int, str, bytes, bool`` (no ``float``, no stringified annotations).
        """

        max_model_len: int = modal.parameter(default=MAX_MODEL_LEN)
        max_num_seqs: int = modal.parameter(default=128)
        gpu_memory_utilization_str: str = modal.parameter(default="0.92")
        enable_prefix_caching: int = modal.parameter(default=0)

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
                    "Run `scripts/smoke_test_modal.py --stage cache` first."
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
        def run_pilot_tasks(
            self,
            *,
            config_name: str,
            chunk_tasks: int = 100,
            resume: bool = False,
        ) -> dict[str, Any]:
            """Execute the 100-task stratified micro-pilot under this container's vLLM config."""
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_S2B_PREFIX
            templates = json.loads(
                (staging_root / "manifests" / "templates.json").read_text(encoding="utf-8")
            )
            pilot_manifest = json.loads(
                (staging_root / "manifests" / "pilot_tasks.json").read_text(encoding="utf-8")
            )
            tasks = expand_shard_tasks(pilot_manifest)
            all_input_ids, tok_info = _pretokenize_tasks(
                tasks, templates, self.tokenizer, max_model_len=int(self.max_model_len)
            )

            out_path = staging_root / "pilot" / f"{config_name}.jsonl"
            skip_path = staging_root / "pilot" / f"{config_name}_skipped.jsonl"

            res = execute_shard_with_engine(
                tasks,
                input_ids_by_task=all_input_ids,
                output_jsonl=out_path,
                skipped_jsonl=skip_path,
                generate_batch_fn=self._make_generate_batch_fn(list(tok_info["stop_token_ids"])),
                gpu_name=self.gpu_name,
                checkpoint_perts=20,
                chunk_tasks=int(chunk_tasks),
                resume=resume,
                commit_fn=staging_vol.commit,
                reload_fn=staging_vol.reload,
                circuit_breaker_min_tasks=10000,  # Pilot evaluates fidelity offline on CPU.
            )

            return dict(
                sanitize_json_payload(
                    {
                        "config_name": config_name,
                        "status": "ok",
                        "error": None,
                        "gpu_name": str(self.gpu_name),
                        "model_load_time_s": float(self.model_load_time_s),
                        "generation_wall_time_s": float(res["generation_wall_time_s"]),
                        "total_generated_tokens": int(res["total_generated_tokens"]),
                        "tokens_per_s": float(res["tokens_per_s"]),
                        "perturbations_per_min": float(res["perturbations_per_min"]),
                        "max_prompt_tokens": int(tok_info["max_prompt_tokens"]),
                        "n_completed": int(res["completed_this_run"]),
                        "n_errors": int(res["errors_this_run"]),
                        "enforce_eager": bool(self.enforce_eager_used),
                        "cuda_graph_fallback_reason": self.cuda_graph_fallback_reason,
                        "package_versions": self.package_versions,
                        "vllm_config": {
                            "max_model_len": int(self.max_model_len),
                            "max_num_seqs": int(self.max_num_seqs),
                            "gpu_memory_utilization_str": str(self.gpu_memory_utilization_str),
                            "enable_prefix_caching": int(self.enable_prefix_caching),
                            "chunk_tasks": int(chunk_tasks),
                        },
                    }
                )
            )

        @modal.method()
        def process_shard(self, shard_spec: dict[str, Any]) -> dict[str, Any]:
            """Execute one isolated shard JSON manifest and commit checkpoints every <=50 perts."""
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_S2B_PREFIX
            context_id = str(shard_spec["context_id"])
            shard_idx = int(shard_spec["shard_idx"])
            checkpoint_perts = int(shard_spec.get("checkpoint_perts", DEFAULT_CHECKPOINT_PERTS))
            chunk_tasks = shard_spec.get("chunk_tasks")
            resume = bool(shard_spec.get("resume", True))

            templates = json.loads(
                (staging_root / "manifests" / "templates.json").read_text(encoding="utf-8")
            )
            shard_manifest_path = (
                staging_root / "manifests" / context_id / f"shard_{shard_idx:03d}.json"
            )
            shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
            tasks = expand_shard_tasks(shard_manifest)
            all_input_ids, tok_info = _pretokenize_tasks(
                tasks, templates, self.tokenizer, max_model_len=int(self.max_model_len)
            )

            out_path = staging_root / "shards" / context_id / f"shard_{shard_idx:03d}.jsonl"
            skip_path = (
                staging_root / "shards" / context_id / f"shard_{shard_idx:03d}_skipped.jsonl"
            )

            res = execute_shard_with_engine(
                tasks,
                input_ids_by_task=all_input_ids,
                output_jsonl=out_path,
                skipped_jsonl=skip_path,
                generate_batch_fn=self._make_generate_batch_fn(list(tok_info["stop_token_ids"])),
                gpu_name=self.gpu_name,
                checkpoint_perts=checkpoint_perts,
                chunk_tasks=int(chunk_tasks) if chunk_tasks is not None else None,
                resume=resume,
                commit_fn=staging_vol.commit,
                reload_fn=staging_vol.reload,
            )

            return dict(
                sanitize_json_payload(
                    {
                        "context_id": context_id,
                        "shard_idx": shard_idx,
                        "gpu_name": str(self.gpu_name),
                        "model_load_time_s": float(self.model_load_time_s),
                        "max_prompt_tokens": int(tok_info["max_prompt_tokens"]),
                        "enforce_eager": bool(self.enforce_eager_used),
                        "package_versions": self.package_versions,
                        **res,
                    }
                )
            )

    def _upload_manifests_to_staging(work_dir: Path) -> None:
        manifests_dir = work_dir / "manifests"
        if not (manifests_dir / "templates.json").is_file():
            raise FileNotFoundError(
                f"Manifests not found in {manifests_dir}. Run `--stage plan` first."
            )
        files_to_upload = [
            p for p in manifests_dir.rglob("*.json") if p.is_file()
        ]
        with staging_vol.batch_upload(force=True) as batch:
            for local_file in files_to_upload:
                rel = local_file.relative_to(manifests_dir).as_posix()
                remote = f"/{STAGING_S2B_PREFIX}/manifests/{rel}"
                batch.put_file(str(local_file), remote)
        print(
            f"[staging] Uploaded {len(files_to_upload)} manifest files to "
            f"{STAGING_VOLUME_NAME}:/{STAGING_S2B_PREFIX}/manifests/"
        )

    def _download_volume_file(remote_relpath: str, local_dest: Path) -> bool:
        try:
            chunks = list(staging_vol.read_file(remote_relpath))
        except FileNotFoundError:
            return False
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        local_dest.write_bytes(b"".join(chunks))
        return True

    def _download_all_shards(
        work_dir: Path,
        *,
        contexts: Sequence[str] = ("tahoe_solid", "k562_aligned"),
    ) -> dict[str, int]:
        plan_path = work_dir / "plan_summary.json"
        if plan_path.is_file():
            shard_counts = json.loads(plan_path.read_text(encoding="utf-8"))["shard_counts"]
        else:
            shard_counts = {
                "tahoe_solid": DEFAULT_TAHOE_SHARDS,
                "k562_aligned": DEFAULT_K562_SHARDS,
            }

        counts: dict[str, int] = {}
        for ctx_id in contexts:
            n_shards = int(shard_counts[ctx_id])
            downloaded = 0
            for s_idx in range(n_shards):
                for suffix in ("", "_skipped"):
                    fname = f"shard_{s_idx:03d}{suffix}.jsonl"
                    remote = f"{STAGING_S2B_PREFIX}/shards/{ctx_id}/{fname}"
                    local_dest = work_dir / "shards" / ctx_id / fname
                    if _download_volume_file(remote, local_dest) and suffix == "":
                        downloaded += 1
            counts[ctx_id] = downloaded
            print(f"[staging] Downloaded {downloaded}/{n_shards} shard JSONLs for {ctx_id}")
        return counts

    @app.local_entrypoint()
    def main(
        stage: str = "plan",
        context: str = "all",
        shards: str = "",
        gpu: str = DEFAULT_GPU,
        max_workers: int = DEFAULT_MAX_WORKERS,
        checkpoint_perts: int = DEFAULT_CHECKPOINT_PERTS,
        max_num_seqs: int = 0,
        gpu_memory_utilization: str = "",
        enable_prefix_caching: int = -1,
        chunk_tasks: int = 0,
        cell_strategy: str = DEFAULT_CELL_STRATEGY,
        catalog_dir: str = str(DEFAULT_CATALOG_DIR),
        work_dir: str = str(DEFAULT_WORK_DIR),
        indices_root: str = str(DEFAULT_INDICES_ROOT),
        artifacts_dir: str = "",
        verify_summary: str = str(DEFAULT_VERIFY_SUMMARY),
        repo_id: str = "",
        private: bool = False,
        resume: bool = True,
    ) -> None:
        """Modal CLI entrypoint supporting all 7 S2B stages."""
        norm_stage = stage.strip().lower().replace("_", "-")
        if norm_stage not in SUPPORTED_STAGES:
            raise ValueError(f"Unsupported --stage {stage!r}; expected one of {SUPPORTED_STAGES}")

        c_dir = Path(catalog_dir)
        w_dir = Path(work_dir)
        i_root = Path(indices_root)
        a_dir = Path(artifacts_dir) if artifacts_dir.strip() else None
        selected_contexts = (
            ("tahoe_solid", "k562_aligned")
            if context.strip().lower() == "all"
            else (context.strip(),)
        )

        if norm_stage == "plan":
            summary = plan_s2b_manifests(
                catalog_dir=c_dir,
                work_dir=w_dir,
                artifacts_dir=a_dir,
                cell_strategy=cell_strategy,
            )
            print(
                f"[S2B plan] total_tasks={summary['n_tasks_total']:,}, "
                f"shards={summary['shard_counts']} (total={summary['n_shards_total']}), "
                f"manifest_bytes={summary['total_manifest_bytes']:,} "
                f"({summary['total_manifest_bytes'] / (1024**2):.2f} MiB < 5.00 MiB)"
            )
            return

        if norm_stage == "pilot":
            if not (w_dir / "manifests" / "pilot_tasks.json").is_file():
                plan_s2b_manifests(
                    catalog_dir=c_dir,
                    work_dir=w_dir,
                    artifacts_dir=a_dir,
                    cell_strategy=cell_strategy,
                )
            _upload_manifests_to_staging(w_dir)

            pilot_dir = w_dir / "pilot"
            pilot_dir.mkdir(parents=True, exist_ok=True)
            config_metrics: dict[str, dict[str, Any]] = {}

            with batch_app.run():
                for cfg in PILOT_CONFIGS:
                    cfg_name = str(cfg["name"])
                    print(
                        f"[S2B pilot] Running {cfg_name} on {gpu} "
                        f"(max_model_len={cfg['max_model_len']}, "
                        f"max_num_seqs={cfg['max_num_seqs']}, "
                        f"mem={cfg['gpu_memory_utilization_str']}, "
                        f"prefix={bool(cfg['enable_prefix_caching'])})..."
                    )
                    try:
                        worker_cls = VLLMBatchWorker.with_options(max_containers=1, gpu=gpu)
                        worker = worker_cls(
                            max_model_len=int(cfg["max_model_len"]),
                            max_num_seqs=int(cfg["max_num_seqs"]),
                            gpu_memory_utilization_str=str(cfg["gpu_memory_utilization_str"]),
                            enable_prefix_caching=int(cfg["enable_prefix_caching"]),
                        )
                        res = worker.run_pilot_tasks.remote(
                            config_name=cfg_name,
                            chunk_tasks=int(cfg["chunk_tasks"]),
                            resume=False,
                        )
                        config_metrics[cfg_name] = dict(res)
                        _download_volume_file(
                            f"{STAGING_S2B_PREFIX}/pilot/{cfg_name}.jsonl",
                            pilot_dir / f"{cfg_name}.jsonl",
                        )
                        print(
                            f"[S2B pilot] {cfg_name}: tok/s={res['tokens_per_s']:.1f}, "
                            f"load={res['model_load_time_s']:.1f}s, "
                            f"gen={res['generation_wall_time_s']:.1f}s, "
                            f"max_prompt_tok={res['max_prompt_tokens']}, "
                            f"errors={res['n_errors']}"
                        )
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        print(f"[S2B pilot] {cfg_name} failed cleanly: {err_msg}", file=sys.stderr)
                        config_metrics[cfg_name] = {
                            "config_name": cfg_name,
                            "status": "failed",
                            "error": err_msg,
                            "vllm_config": dict(cfg),
                        }

            templates = json.loads(
                (w_dir / "manifests" / "templates.json").read_text(encoding="utf-8")
            )
            plan_summary = json.loads((w_dir / "plan_summary.json").read_text(encoding="utf-8"))
            pilot_summary = evaluate_pilot_configs(
                pilot_dir,
                config_metrics,
                templates,
                total_tasks_by_branch=plan_summary["n_tasks_by_branch"],
                gpu=gpu,
                max_workers=max_workers,
            )
            pilot_summary_path = w_dir / "pilot_summary.json"
            pilot_summary_path.write_text(
                json.dumps(pilot_summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"[S2B pilot] Saved {pilot_summary_path}")
            print(
                f"[S2B pilot] Winner: {pilot_summary['winner_config_name']} | "
                f"Projection: {json.dumps(pilot_summary['projection'], indent=2)}"
            )
            return

        if norm_stage == "generate":
            _upload_manifests_to_staging(w_dir)
            plan_summary = json.loads((w_dir / "plan_summary.json").read_text(encoding="utf-8"))
            shard_counts = plan_summary["shard_counts"]

            # Resolve vLLM params from winning pilot config unless explicitly overridden.
            eff_max_num_seqs = 128
            eff_mem_str = "0.92"
            eff_prefix = 0
            eff_chunk_tasks = int(checkpoint_perts) * N_REPEATS
            pilot_summary_path = w_dir / "pilot_summary.json"
            if pilot_summary_path.is_file():
                ps = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
                win_cfg = ps.get("winner_vllm_config")
                if isinstance(win_cfg, Mapping):
                    eff_max_num_seqs = int(win_cfg.get("max_num_seqs", eff_max_num_seqs))
                    eff_mem_str = str(win_cfg.get("gpu_memory_utilization_str", eff_mem_str))
                    eff_prefix = int(win_cfg.get("enable_prefix_caching", eff_prefix))
            if max_num_seqs > 0:
                eff_max_num_seqs = int(max_num_seqs)
            if gpu_memory_utilization.strip():
                eff_mem_str = gpu_memory_utilization.strip()
            if enable_prefix_caching in (0, 1):
                eff_prefix = int(enable_prefix_caching)
            if chunk_tasks > 0:
                eff_chunk_tasks = int(chunk_tasks)

            shard_filter = (
                {int(tok.strip()) for tok in shards.split(",") if tok.strip()}
                if shards.strip()
                else None
            )
            shard_specs: list[dict[str, Any]] = []
            for ctx_id in selected_contexts:
                for s_idx in range(int(shard_counts[ctx_id])):
                    if shard_filter is not None and s_idx not in shard_filter:
                        continue
                    shard_specs.append(
                        {
                            "context_id": ctx_id,
                            "shard_idx": s_idx,
                            "checkpoint_perts": int(checkpoint_perts),
                            "chunk_tasks": int(eff_chunk_tasks),
                            "resume": bool(resume),
                        }
                    )

            print(
                f"[S2B generate] Dispatching {len(shard_specs)} shards on {gpu} "
                f"(max_workers={max_workers}, max_num_seqs={eff_max_num_seqs}, "
                f"mem={eff_mem_str}, prefix={bool(eff_prefix)}, resume={resume})..."
            )
            with batch_app.run():
                worker_cls = VLLMBatchWorker.with_options(
                    max_containers=int(max_workers), gpu=gpu
                )
                worker = worker_cls(
                    max_model_len=MAX_MODEL_LEN,
                    max_num_seqs=eff_max_num_seqs,
                    gpu_memory_utilization_str=eff_mem_str,
                    enable_prefix_caching=eff_prefix,
                )
                shard_results = list(worker.process_shard.map(shard_specs))

            tot_sv = sum(
                int(r.get("circuit_breaker", {}).get("n_syntax_valid_tokens", 0))
                for r in shard_results
            )
            tot_tv = sum(
                int(r.get("circuit_breaker", {}).get("n_total_tokens", 0)) for r in shard_results
            )
            tot_hv = sum(
                int(r.get("circuit_breaker", {}).get("n_head_valid_tokens", 0))
                for r in shard_results
            )
            tot_ht = sum(
                int(r.get("circuit_breaker", {}).get("n_head_total_tokens", 0))
                for r in shard_results
            )
            tot_late_loops = sum(int(r.get("n_late_tail_loop_seqs", 0)) for r in shard_results)
            gen_summary = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "gpu": gpu,
                "max_workers": int(max_workers),
                "vllm_config": {
                    "max_model_len": MAX_MODEL_LEN,
                    "max_num_seqs": eff_max_num_seqs,
                    "gpu_memory_utilization_str": eff_mem_str,
                    "enable_prefix_caching": eff_prefix,
                    "chunk_tasks": eff_chunk_tasks,
                },
                "n_shards": len(shard_results),
                "total_completed": sum(int(r["completed_this_run"]) for r in shard_results),
                "total_resumed": sum(int(r["skipped_resumed"]) for r in shard_results),
                "total_errors": sum(int(r["errors_this_run"]) for r in shard_results),
                "total_generated_tokens": sum(
                    int(r["total_generated_tokens"]) for r in shard_results
                ),
                "total_generation_gpu_seconds": sum(
                    float(r["generation_wall_time_s"]) for r in shard_results
                ),
                "head500_malformed_token_rate": (
                    1.0 - (float(tot_hv) / float(tot_ht)) if tot_ht > 0 else 0.0
                ),
                "malformed_token_rate": (
                    1.0 - (float(tot_sv) / float(tot_tv)) if tot_tv > 0 else 0.0
                ),
                "n_late_tail_loop_seqs": int(tot_late_loops),
                "shards": shard_results,
            }
            gen_path = w_dir / "generation_summary.json"
            gen_path.write_text(
                json.dumps(gen_summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"[S2B generate] Done: completed={gen_summary['total_completed']:,}, "
                f"resumed={gen_summary['total_resumed']:,}, errors={gen_summary['total_errors']}"
            )
            return

        if norm_stage == "download":
            _download_all_shards(w_dir, contexts=selected_contexts)
            return

        if norm_stage == "build-cpu":
            res = build_all_indices_cpu(
                catalog_dir=c_dir,
                shards_dir=w_dir / "shards",
                indices_root=i_root,
                artifacts_dir=a_dir,
                contexts=selected_contexts,
                cell_strategy=cell_strategy,
            )
            print(f"[S2B build-cpu] Built contexts: {list(res['contexts'].keys())}")
            return

        if norm_stage == "verify":
            rep = verify_all_indices(
                i_root,
                summary_output=Path(verify_summary),
                work_dir=w_dir,
                contexts=selected_contexts,
            )
            print(f"[S2B verify] all_passed={rep['all_passed']} -> {verify_summary}")
            if not rep["all_passed"]:
                raise SystemExit(1)
            return

        if norm_stage == "publish":
            pub = publish_to_hf_datasets(
                i_root,
                repo_id=repo_id,
                index_version=INDEX_VERSION,
                private=private,
                contexts=selected_contexts,
            )
            print(f"[S2B publish] Published {pub['repo_id']}@{pub['index_version']}")
            return


# ---------------------------------------------------------------------------
# Pure-CPU CLI entrypoint (`python scripts/build_index_modal.py --stage ...`)
# ---------------------------------------------------------------------------


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PhenoCel S2B batch index planner, CPU builder, verifier, and HF publisher."
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=list(SUPPORTED_STAGES),
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--context",
        type=str,
        default="all",
        help="all | tahoe_solid | k562_aligned",
    )
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--indices-root", type=Path, default=DEFAULT_INDICES_ROOT)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--cell-strategy", type=str, default=DEFAULT_CELL_STRATEGY)
    parser.add_argument("--verify-summary", type=Path, default=DEFAULT_VERIFY_SUMMARY)
    parser.add_argument("--repo-id", type=str, default="")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--skip-positive-controls", action="store_true")
    return parser.parse_args(list(argv) if argv is not None else None)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CPU stages cleanly without requiring Modal."""
    args = parse_cli_args(argv)
    stage = args.stage.strip().lower()
    selected_contexts = (
        ("tahoe_solid", "k562_aligned")
        if args.context.strip().lower() == "all"
        else (args.context.strip(),)
    )

    if stage in {"pilot", "generate", "download"}:
        print(
            f"Stage {stage!r} requires Modal. Invoke via "
            "`uv run --no-sync --with 'modal>=0.64' modal run "
            f"scripts/build_index_modal.py --stage {stage}`.",
            file=sys.stderr,
        )
        return 2

    if stage == "plan":
        summary = plan_s2b_manifests(
            catalog_dir=args.catalog_dir,
            work_dir=args.work_dir,
            artifacts_dir=args.artifacts_dir,
            cell_strategy=args.cell_strategy,
        )
        print(
            f"[S2B plan] total_tasks={summary['n_tasks_total']:,}, "
            f"shards={summary['shard_counts']} (total={summary['n_shards_total']}), "
            f"manifest_bytes={summary['total_manifest_bytes']:,} "
            f"({summary['total_manifest_bytes'] / (1024**2):.2f} MiB < 5.00 MiB)"
        )
        return 0

    if stage == "build-cpu":
        res = build_all_indices_cpu(
            catalog_dir=args.catalog_dir,
            shards_dir=args.work_dir / "shards",
            indices_root=args.indices_root,
            artifacts_dir=args.artifacts_dir,
            contexts=selected_contexts,
            cell_strategy=args.cell_strategy,
        )
        print(f"[S2B build-cpu] Built contexts: {list(res['contexts'].keys())}")
        return 0

    if stage == "verify":
        rep = verify_all_indices(
            args.indices_root,
            summary_output=args.verify_summary,
            work_dir=args.work_dir,
            contexts=selected_contexts,
            check_positive_controls=not args.skip_positive_controls,
        )
        print(f"[S2B verify] all_passed={rep['all_passed']} -> {args.verify_summary}")
        return 0 if rep["all_passed"] else 1

    if stage == "publish":
        pub = publish_to_hf_datasets(
            args.indices_root,
            repo_id=args.repo_id,
            index_version=INDEX_VERSION,
            private=args.private,
            contexts=selected_contexts,
            check_positive_controls=not args.skip_positive_controls,
        )
        print(f"[S2B publish] Published {pub['repo_id']}@{pub['index_version']}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
