"""Gate 5 quantization benchmark harness for ``google/cellgemma-e4b`` (bf16 vs int8 vs nf4).

Evaluates whether safe transformer-block quantization (preserving ``embed_tokens``,
Per-Layer Embeddings [PLE], and tied ``lm_head`` strictly in ``bfloat16``) retains
perturbational fidelity on ``Gemma4ForCausalLM`` across a stratified 50-perturbation
panel (25 ``tahoe_solid`` drugs + 15 ``k562_aligned`` drugs + 10 ``k562_aligned``
CRISPRi knockdowns).

Stages:
1. ``--stage plan`` (CPU, $0): selects the deterministic 50-perturbation panel from
   ``.cache/catalogs/v0.1/``, reuses ``.cache/s2b/v0.1/manifests/templates.json`` to
   emit ``panel_manifest.json`` + compact ``templates_subset.json`` (< 1 MB), and
   verifies 100% SHA-256 prompt parity against ``PromptBuilder``.
2. ``--stage smoke`` (Modal ``L40S``, target < $0.25): runs strict post-load
   ``bfloat16`` PLE/embedding/``lm_head`` & CUDA-only programmatic audits across
   ``bf16``, ``int8``, and ``nf4``; runs a 3-prompt greedy 128-token head-fidelity
   probe; runs a 3-prompt official-sampling 256-token syntax/vocab probe; and runs
   a realistic-KV (>= 3,500 token) 32-step timed decode probe (``batch_size``
   ``50 -> 25 -> 16 -> 8``) to project worst-case static 4,096-step GPU-hours and
   gross USD cost for ``n_repeats = 1, 2, 3``.
3. ``--stage run`` (Modal ``L40S``, hard ``--max-budget-usd 3.80`` guard): runs
   ``bf16_ref`` and ``bf16_ceiling`` sequentially inside one warm ``bf16`` container,
   plus ``int8`` and ``nf4`` containers, with strictly independent RNG streams per
   config, separate ``tahoe_native`` and ``k562_aligned`` batching, automatic OOM
   batch-size halving down to 1, per-batch JSONL checkpointing keyed by
   ``prompt_sha256`` (``resume=True``), and automatic local download.
4. ``--stage analyze`` (CPU offline, $0): computes decontaminated 2026 quantization
   metrics with ZERO global absolute-expression Pearson:
   - Primary intra-stratum PDS (``L1`` and ``1 - cos``, 1-indexed tie-aware midrank,
     collapsed-model chance = ``0.500``) on ``residual_delta`` and stratum-centered
     ``predicted_lfc`` (plus clearly labeled secondary pooled LFC diagnostic noting
     ``b - c`` mean-delta stratum bias).
   - DES (directional recovery rate & signed DEG Jaccard), delta-Pearson, and
     delta-Spearman on BOTH ``residual_delta`` and ``predicted_lfc`` over ``bf16_ref``
     active DEGs (emitted & top-150/polarity) and full vocabulary.
   - Stage 1 Top-50 signed Jaccard, RBO_0.9 (finite-normalized & raw), Top-150
     Jaccard, consensus weight correlations, and per-repeat mean diagnostic.
   - Downstream ``DualSpaceScorer`` tau and Top-25 concordance vs local v0.1 indices.
   - Zero-GPU-cost cross-engine diagnostic (``bf16_ref`` ``transformers`` vs S2B ``vLLM``).
   - Gate 5 decision block (literal ``DEVELOPMENT_PLAN.md`` §2.2 + relative stochastic
     ceiling retention + greedy smoke concordance).

Strict module invariants:
- NO ``from __future__ import annotations`` (``modal==1.7.0`` ``modal.parameter()``
  requires evaluated runtime annotations and only supports ``int, str, bytes, bool``).
- ZERO unconditional top-level imports of ``torch``, ``transformers``,
  ``bitsandbytes``, ``accelerate``, ``modal``, ``pandas``, or ``psutil``.
- ``phenocel.*``, ``pyarrow``, ``scipy``, and ``huggingface_hub`` are lazily
  imported inside CPU functions so remote GPU containers import cleanly.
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
# Pinned model, quantization, sampling, and Modal constants
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"
INDEX_VERSION: Final[str] = "v0.1"

TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0

MAX_MODEL_LEN: Final[int] = 12288
MAX_NEW_TOKENS: Final[int] = 4096
CONCENTRATION_UM: Final[float] = 0.5
SAMPLING_TEMPERATURE: Final[float] = 0.7
SAMPLING_TOP_P: Final[float] = 0.95
SAMPLING_TOP_K: Final[int] = 64

SMOKE_GREEDY_MAX_NEW_TOKENS: Final[int] = 128
SMOKE_SAMPLING_MAX_NEW_TOKENS: Final[int] = 256
SMOKE_PROBE_DECODE_STEPS: Final[int] = 32
SMOKE_MIN_REALISTIC_PROMPT_TOKENS: Final[int] = 3500
# Empirically verified on 48 GB L40S at pad_len=4914: batch_size=50 OOMs in bf16, nf4,
# and triggers a hard C++ exit(1) in bitsandbytes Linear8bitLt (/src/csrc/ops.cu:421).
# Starting at 25 fits comfortably (bf16=34.27 GB, nf4=28.90 GB) with safe KV headroom.
SMOKE_BATCH_CANDIDATES: Final[tuple[int, ...]] = (25, 16, 8)
SAFE_BATCH50_PEAK_VRAM_GB: Final[float] = 36.0

MAX_PLANNED_REPEATS: Final[int] = 5
DEFAULT_GPU: Final[str] = "L40S"
HARD_BUDGET_CAP_USD: Final[float] = 3.80
RECOMMEND_N3_MAX_USD: Final[float] = 3.30
RECOMMEND_N2_MAX_USD: Final[float] = 3.80
CONTAINER_STARTUP_OVERHEAD_SEC: Final[float] = 30.0

GPU_HOURLY_USD: Final[dict[str, float]] = {
    "L40S": 1.95,
    "A100": 2.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
STAGING_VOLUME_NAME: Final[str] = "phenocel-index-staging"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"
STAGING_MOUNT_PATH: Final[str] = "/staging"
STAGING_S3B_PREFIX: Final[str] = "s3b/v0.1"

DEFAULT_CATALOG_DIR: Final[Path] = Path(".cache/catalogs/v0.1")
DEFAULT_S2B_TEMPLATES_PATH: Final[Path] = Path(".cache/s2b/v0.1/manifests/templates.json")
DEFAULT_S2B_SHARDS_DIR: Final[Path] = Path(".cache/s2b/v0.1/shards")
DEFAULT_WORK_DIR: Final[Path] = Path(".cache/s3b/v0.1")
DEFAULT_INDICES_ROOT: Final[Path] = Path(".cache/indices/v0.1")
DEFAULT_BENCHMARK_OUTPUT: Final[Path] = Path("benchmarks/s3b_gate5_quantization.json")

# Verified Gemma4ForCausalLM skip list for transformers==5.25.0 + bitsandbytes==0.50.2.
# transformers==5.25.0 disables get_keys_to_not_convert() when llm_int8_skip_modules
# is non-None, so "lm_head" MUST be listed explicitly alongside embeddings and PLE!
BNB_SKIP_MODULES: Final[tuple[str, ...]] = (
    "lm_head",
    "embed_tokens",
    "embed_tokens_per_layer",
    "per_layer_model_projection",
    "per_layer_input_gate",
    "per_layer_projection",
)
PLE_LINEAR_NAMES: Final[frozenset[str]] = frozenset(
    {"per_layer_model_projection", "per_layer_input_gate", "per_layer_projection"}
)
ATTN_LINEAR_NAMES: Final[frozenset[str]] = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
MLP_LINEAR_NAMES: Final[frozenset[str]] = frozenset({"gate_proj", "up_proj", "down_proj"})
QUANT_TARGET_LINEAR_NAMES: Final[frozenset[str]] = ATTN_LINEAR_NAMES | MLP_LINEAR_NAMES

QUANT_MODES: Final[tuple[str, ...]] = ("bf16", "int8", "nf4")
RUN_CONFIG_NAMES: Final[tuple[str, ...]] = ("bf16_ref", "bf16_ceiling", "int8", "nf4")
SUPPORTED_STAGES: Final[tuple[str, ...]] = ("plan", "smoke", "run", "download", "analyze")

# Stratified 50-perturbation Gate 5 panel anchors (25 tahoe + 15 k562 drugs + 10 k562 CRISPRi).
PANEL_TAHOE_EGFR_MAPK_ANCHORS: Final[tuple[str, ...]] = (
    "osimertinib",
    "gefitinib",
    "erlotinib",
    "trametinib",
    "vemurafenib",
)
PANEL_TAHOE_B2_S1B_ANCHORS: Final[tuple[str, ...]] = (
    "imatinib",
    "vorinostat",
    "everolimus",
    "bortezomib",
    "palbociclib",
)
PANEL_TAHOE_DIVERSE_COUNT: Final[int] = 15

PANEL_K562_B2_DRUGS: Final[tuple[str, ...]] = (
    "imatinib",
    "dasatinib",
    "vorinostat",
    "panobinostat",
    "everolimus",
    "jq1-(+)",
    "tanespimycin",
    "bortezomib",
    "etoposide",
    "methotrexate",
)
PANEL_K562_DISTRACTOR_DRUGS: Final[tuple[str, ...]] = (
    "erlotinib",
    "dexamethasone",
    "metformin",
    "atorvastatin",
    "celecoxib",
)
PANEL_K562_CRISPR_GENES: Final[tuple[str, ...]] = (
    "ABL1",
    "BCR",
    "HDAC1",
    "MTOR",
    "MYC",
    "HSP90AA1",
    "PSMB5",
    "TOP2A",
    "AURKB",
    "DHFR",
)

# 3 real smoke-probe prompts (1 per branch, repeat_idx=0).
SMOKE_PROBE_SPECS: Final[tuple[tuple[str, str], ...]] = (
    ("tahoe_native", "imatinib"),
    ("tahoe_renorm", "imatinib"),
    ("k562_crispr", "ABL1"),
)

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


# ---------------------------------------------------------------------------
# Container-safe pure-Python + NumPy helpers (zero heavy imports)
# ---------------------------------------------------------------------------


def sanitize_json_payload(payload: Any) -> Any:
    """Round-trip remote Modal return values through strict JSON (forbids NaN/TorchVersion)."""
    return json.loads(json.dumps(payload, allow_nan=False))


def compute_config_task_seed(config_name: str, prompt_sha256: str, repeat_idx: int) -> int:
    """Return a deterministic 31-bit seed strictly independent across ``config_name``.

    Adjustment #2: hashing ``f"{config_name}|{prompt_sha256}|{repeat_idx}"`` guarantees
    that ``bf16_ref``, ``bf16_ceiling``, ``int8``, and ``nf4`` draw from completely
    independent RNG streams (zero shared-noise correlation bias).
    """
    cfg = str(config_name).strip()
    if not cfg:
        raise ValueError("config_name must be non-empty")
    digest = hashlib.sha256(f"{cfg}|{prompt_sha256}|{int(repeat_idx)}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def compute_config_batch_seed(
    config_name: str,
    batch_idx: int,
    first_prompt_sha256: str,
    *,
    sub_batch_tag: str = "",
) -> int:
    """Return a deterministic 31-bit CUDA batch seed strictly independent per config & batch."""
    cfg = str(config_name).strip()
    if not cfg:
        raise ValueError("config_name must be non-empty")
    raw = f"{cfg}|{int(batch_idx)}|{first_prompt_sha256}"
    if sub_batch_tag:
        raw = f"{raw}|{sub_batch_tag}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def format_concentration_um_pure(concentration_um: float) -> str:
    """Format strictly positive micromolar concentration identically to ``prompt_builder``."""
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
    """Extract normalized ``tahoe``, ``k562``, and ``shared_18127`` gene lists."""
    raw = templates["gene_vocabs"]

    def _as_list(entry: Any) -> list[str]:
        if isinstance(entry, str):
            return [g.strip().upper() for g in entry.split() if g.strip()]
        return [str(g).strip().upper() for g in entry if str(g).strip()]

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
    """Reconstruct exact non-conversational Gemma 4 turn prompt and verify SHA-256."""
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
                f"Invalid kg_sentences entry for {gene_symbol!r}: must be descriptive text"
            )
        perturbation_text = f"Gene knockdown: {sentence}"
    else:
        raise ValueError(f"Unsupported task modality {modality!r}")

    template_key = str(task["template_key"])
    cell_templates = templates["cell_templates"]
    if template_key not in cell_templates:
        raise KeyError(f"Missing cell template {template_key!r} in templates")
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


def build_left_padded_batch(
    token_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Left-pad pre-tokenized ID sequences and produce matching binary attention masks."""
    if not token_id_lists:
        raise ValueError("token_id_lists must be non-empty")
    max_len = max(len(seq) for seq in token_id_lists)
    if max_len <= 0:
        raise ValueError("All sequences in token_id_lists are empty")

    padded_ids: list[list[int]] = []
    attention_masks: list[list[int]] = []
    for seq in token_id_lists:
        seq_list = [int(tok) for tok in seq]
        pad_len = max_len - len(seq_list)
        padded_ids.append([int(pad_token_id)] * pad_len + seq_list)
        attention_masks.append([0] * pad_len + [1] * len(seq_list))
    return padded_ids, attention_masks


def trim_generated_token_ids(
    gen_ids: Sequence[int],
    *,
    stop_token_ids: AbstractSet[int],
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[list[int], int, str]:
    """Strip trailing stop/pad tokens from batched ``transformers`` generation slices."""
    ids = [int(tok) for tok in gen_ids]
    for idx, tok in enumerate(ids):
        if tok in stop_token_ids:
            return ids[:idx], idx + 1, "eos_or_eot"

    trimmed = list(ids)
    if pad_token_id is not None:
        while trimmed and trimmed[-1] == pad_token_id:
            trimmed.pop()

    gen_count = len(trimmed)
    finish_reason = "length" if gen_count >= max_new_tokens else "eos_or_eot"
    return trimmed, gen_count, finish_reason


def _pretokenize_tasks(
    tasks: Sequence[Mapping[str, Any]],
    templates: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_new_tokens: int = MAX_NEW_TOKENS,
    max_model_len: int = MAX_MODEL_LEN,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Reconstruct, SHA-256 verify, and pre-tokenize tasks with ``add_special_tokens=False``."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(eot_id, list):
        eot_id = eot_id[0] if eot_id else None
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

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
        valid_ids = validate_pretokenized_ids(
            raw_ids,
            bos_id,
            max_new_tokens=int(task.get("max_new_tokens", max_new_tokens)),
            max_model_len=max_model_len,
        )
        all_input_ids.append(valid_ids)
        tok_len = len(valid_ids)
        max_prompt_tokens = max(max_prompt_tokens, tok_len)
        min_prompt_tokens = min(min_prompt_tokens, tok_len)

    info = {
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "eos_token_id": int(eos_id) if eos_id is not None else None,
        "eot_token_id": int(eot_id) if isinstance(eot_id, int) else None,
        "pad_token_id": int(pad_id),
        "stop_token_ids": stop_token_ids,
        "max_prompt_tokens": int(max_prompt_tokens),
        "min_prompt_tokens": int(min_prompt_tokens) if tasks else 0,
        "max_model_len": int(max_model_len),
    }
    return all_input_ids, info


def expand_panel_tasks(
    panel_manifest: Mapping[str, Any],
    *,
    n_repeats: int,
    config_name: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[dict[str, Any]]:
    """Expand ``panel_manifest.json`` into standardized task dicts with independent seeds."""
    if isinstance(n_repeats, bool) or n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1 (got {n_repeats!r})")
    branch_defaults: Mapping[str, Mapping[str, Any]] = panel_manifest["branch_defaults"]
    s2b_hints: Mapping[str, Any] = panel_manifest.get("s2b_length_hints") or {}
    tasks: list[dict[str, Any]] = []
    for pert in panel_manifest["perturbations"]:
        branch = str(pert["branch"])
        bdef = branch_defaults[branch]
        modality = str(bdef["modality"])
        decoder_name = str(bdef["decoder_name"])
        conc = bdef.get("concentration_um")
        available_repeats = pert["repeats"]
        if len(available_repeats) < n_repeats:
            raise ValueError(
                f"Perturbation {pert['perturbation_id']!r} only has {len(available_repeats)} "
                f"planned repeats (< requested n_repeats={n_repeats})"
            )
        for rep_entry in available_repeats[:n_repeats]:
            repeat_idx, cell_idx, prompt_sha256 = rep_entry
            r_int = int(repeat_idx)
            c_int = int(cell_idx)
            sha_str = str(prompt_sha256)
            raw_hint = s2b_hints.get(sha_str)
            task: dict[str, Any] = {
                "task_id": f"{config_name}|{pert['context_id']}|{pert['perturbation_id']}|r{r_int}",
                "config_name": str(config_name),
                "stratum": str(pert["stratum"]),
                "context_id": str(pert["context_id"]),
                "branch": branch,
                "decoder_name": decoder_name,
                "perturbation_id": str(pert["perturbation_id"]),
                "name": str(pert["name"]),
                "modality": modality,
                "repeat_idx": r_int,
                "cell_idx": c_int,
                "template_key": f"{branch}_{c_int}",
                "seed": compute_config_task_seed(config_name, sha_str, r_int),
                "max_new_tokens": int(max_new_tokens),
                "prompt_sha256": sha_str,
                "expected_gen_tokens": int(raw_hint) if raw_hint is not None else None,
            }
            if modality == "small_molecule":
                task["drug_name"] = str(pert["name"])
                task["smiles"] = str(pert["smiles"])
                task["concentration_um"] = float(conc)
            elif modality == "crispr_knockdown":
                task["gene_symbol"] = str(pert["name"]).strip().upper()
                task["concentration_um"] = None
            tasks.append(task)
    return tasks


def order_tasks_for_length_bucketed_batches(
    pending_tasks: Sequence[Mapping[str, Any]],
    batch_size: int,
) -> list[list[dict[str, Any]]]:
    """Partition pending tasks into length-bucketed static batches with zero bias.

    - ``tahoe_native`` tasks are isolated from ``k562_aligned`` and sorted by ascending
      S2B ``expected_gen_tokens`` (fallback deterministic ``(repeat_idx, perturbation_id)``)
      so short ``tahoe_native`` prompts terminate early together.
    - ``k562_aligned`` tasks place ``tahoe_renorm`` (shorter prompt length ``<= 4,247``)
      ahead of ``k562_crispr`` (prompt length up to ``4,914``) to reduce left-padding.
    """
    eff_bs = max(1, int(batch_size))
    tahoe_group = sorted(
        [dict(t) for t in pending_tasks if str(t["branch"]) == "tahoe_native"],
        key=lambda t: (
            int(t["expected_gen_tokens"])
            if t.get("expected_gen_tokens") is not None
            else 999_999,
            int(t["repeat_idx"]),
            str(t["perturbation_id"]),
        ),
    )
    k562_group = sorted(
        [dict(t) for t in pending_tasks if str(t["branch"]) != "tahoe_native"],
        key=lambda t: (
            0 if str(t["branch"]) == "tahoe_renorm" else 1,
            int(t["expected_gen_tokens"])
            if t.get("expected_gen_tokens") is not None
            else 999_999,
            int(t["repeat_idx"]),
            str(t["perturbation_id"]),
        ),
    )
    batches: list[list[dict[str, Any]]] = []
    if tahoe_group:
        batches.extend(_iter_chunks(tahoe_group, eff_bs))
    if k562_group:
        batches.extend(_iter_chunks(k562_group, eff_bs))
    return batches


def select_smoke_probe_tasks(
    panel_manifest: Mapping[str, Any],
    *,
    config_name: str,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    """Select the 3 canonical real smoke prompts (``tahoe_native``, ``tahoe_renorm``, ``k562``)."""
    all_r0 = expand_panel_tasks(
        panel_manifest, n_repeats=1, config_name=config_name, max_new_tokens=max_new_tokens
    )
    selected: list[dict[str, Any]] = []
    for branch, target_name in SMOKE_PROBE_SPECS:
        target_lower = target_name.strip().lower()
        match = next(
            (
                t
                for t in all_r0
                if t["branch"] == branch and str(t["name"]).strip().lower() == target_lower
            ),
            None,
        )
        if match is None:
            # Fallback for tiny synthetic unit-test panels.
            match = next((t for t in all_r0 if t["branch"] == branch), None)
        if match is None:
            raise KeyError(f"Smoke probe prompt not found for ({branch!r}, {target_name!r})")
        selected.append(match)
    return selected


def parse_and_dedup_stage1(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse Stage 1 ``+GENE``/``-GENE`` tokens with first-occurrence-wins across BOTH signs."""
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


def parse_and_dedup_stage1_ordered(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> list[str]:
    """Return deduplicated signed tokens ``["+G1", "-G2", ...]`` in emission order."""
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
        weights[gene] = 1.0 / math.log2(rank + 1)
    for rank, gene in enumerate(down_genes, start=1):
        weights[gene] = -1.0 / math.log2(rank + 1)
    return weights


def aggregate_stage1_consensus(
    replicate_lists: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Aggregate deduplicated Stage 1 replicates into ``(w_bar, pi)``."""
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
        (gene.upper(), float(weight))
        for gene, weight in w_bar.items()
        if weight != 0.0 and math.isfinite(weight)
    ]
    items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    if top_k is not None:
        items = items[: max(0, int(top_k))]
    return [f"+{gene}" if weight > 0.0 else f"-{gene}" for gene, weight in items]


def evaluate_stage1_token_validity(
    raw_text: str,
    valid_gene_vocab: AbstractSet[str] | Mapping[str, Any],
) -> dict[str, Any]:
    """Measure Stage 1 syntax validity, gene-vocabulary validity, and sign balance."""
    up, down, stats = parse_and_dedup_stage1(raw_text, valid_gene_vocab)
    n_tokens = int(stats["n_total_tokens"])
    n_syntax = int(stats["n_syntax_valid"])
    n_vocab = int(stats["n_vocab_valid"])
    n_unique = len(up) + len(down)
    return {
        "n_tokens": n_tokens,
        "n_syntax_valid": n_syntax,
        "n_vocab_valid": n_vocab,
        "n_unique_up": len(up),
        "n_unique_down": len(down),
        "n_duplicate": int(stats["n_duplicate"]),
        "n_sign_conflict": int(stats["n_sign_conflict"]),
        "syntax_valid_rate": float(n_syntax / n_tokens) if n_tokens > 0 else 0.0,
        "vocab_valid_rate": float(n_vocab / n_tokens) if n_tokens > 0 else 0.0,
        "up_fraction": float(len(up) / n_unique) if n_unique > 0 else 0.0,
        "is_empty": n_tokens == 0,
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
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
        fh.flush()


def _iter_chunks(items: Sequence[Any], chunk_size: int) -> list[list[Any]]:
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def _run_batch_with_oom_halving(
    batch_items: Sequence[Any],
    run_fn: Callable[[Sequence[Any], str], list[dict[str, Any]]],
    make_error_record_fn: Callable[[Any, BaseException], dict[str, Any]],
    *,
    cleanup_fn: Callable[[], None] | None = None,
    sub_tag: str = "root",
) -> list[dict[str, Any]]:
    """Run ``run_fn`` on ``batch_items`` with recursive halving down to ``batch_size=1``."""
    if not batch_items:
        return []
    try:
        return run_fn(batch_items, sub_tag)
    except Exception as exc:
        if cleanup_fn is not None:
            cleanup_fn()
        n = len(batch_items)
        if n == 1:
            return [make_error_record_fn(batch_items[0], exc)]
        mid = max(1, n // 2)
        left = _run_batch_with_oom_halving(
            batch_items[:mid],
            run_fn,
            make_error_record_fn,
            cleanup_fn=cleanup_fn,
            sub_tag=f"{sub_tag}L",
        )
        right = _run_batch_with_oom_halving(
            batch_items[mid:],
            run_fn,
            make_error_record_fn,
            cleanup_fn=cleanup_fn,
            sub_tag=f"{sub_tag}R",
        )
        return left + right


def _query_gpu_name_no_cuda_init() -> str:
    """Query GPU model name via ``nvidia-smi`` without initializing CUDA."""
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


# ---------------------------------------------------------------------------
# Strict Post-Load Quantization Audit (Adjustment #3)
# ---------------------------------------------------------------------------


def audit_quantized_model(
    model: Any,
    quant_mode: str,
    *,
    require_cuda: bool = True,
    expected_num_layers: int | None = None,
) -> dict[str, Any]:
    """Programmatically verify ALL ``Gemma4ForCausalLM`` quantization invariants.

    Fails fast with ``RuntimeError`` if ANY invariant is violated:
    1. 100% of parameters reside on ``cuda:0`` (zero CPU/meta offload) when ``require_cuda=True``.
    2. ``embed_tokens.weight.dtype == torch.bfloat16`` and
       ``embed_tokens_per_layer.weight.dtype == torch.bfloat16``.
    3. ``lm_head`` is exact ``torch.nn.Linear`` (NOT a bnb subclass),
       ``weight.dtype == torch.bfloat16``, and weight-tied to ``embed_tokens``
       (``lm_head.weight.data_ptr() == embed_tokens.weight.data_ptr()``).
    4. ``per_layer_model_projection`` (1) + ``per_layer_input_gate`` (L) +
       ``per_layer_projection`` (L) = ``2*L + 1`` PLE linears (85 for Gemma 4 E4B)
       are ALL exact ``torch.nn.Linear`` with ``weight.dtype == torch.bfloat16``.
    5. ALL attention (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``) and MLP
       (``gate_proj``, ``up_proj``, ``down_proj``) linears are:
       - exact ``torch.nn.Linear`` in ``bfloat16`` for ``bf16``
       - ``bnb.nn.Linear8bitLt`` for ``int8``
       - ``bnb.nn.Linear4bit`` (with ``nf4``) for ``nf4``
       and ZERO modules outside attention/MLP are quantized.
    """
    import torch

    if quant_mode not in QUANT_MODES:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}; expected one of {QUANT_MODES}")

    bnb_linear8: type[Any] | None = None
    bnb_linear4: type[Any] | None = None
    if quant_mode in ("int8", "nf4"):
        import bitsandbytes as bnb

        bnb_linear8 = bnb.nn.Linear8bitLt
        bnb_linear4 = bnb.nn.Linear4bit

    violations: list[str] = []

    # 1. Verify 100% of parameters reside on cuda:0 (zero CPU/meta offload).
    param_devices: dict[str, int] = {}
    n_params_checked = 0
    for pname, param in model.named_parameters():
        n_params_checked += 1
        dev_str = str(param.device)
        param_devices[dev_str] = param_devices.get(dev_str, 0) + 1
        if (
            require_cuda
            and (param.device.type != "cuda" or param.device.index != 0)
            and len(violations) < 20
        ):
            violations.append(f"Parameter {pname!r} on {dev_str}, expected cuda:0")

    # Resolve expected layer count from model.config when not explicitly given.
    cfg = getattr(model, "config", None)
    num_layers = (
        int(expected_num_layers)
        if expected_num_layers is not None
        else int(getattr(cfg, "num_hidden_layers", 42))
    )
    expected_ple_total = 2 * num_layers + 1

    # 2. Direct attribute checks for embed_tokens, embed_tokens_per_layer, lm_head, PLE root.
    inner_model = getattr(model, "model", None)
    embed_tokens = getattr(inner_model, "embed_tokens", None) if inner_model is not None else None
    embed_ple = (
        getattr(inner_model, "embed_tokens_per_layer", None) if inner_model is not None else None
    )
    ple_model_proj = (
        getattr(inner_model, "per_layer_model_projection", None)
        if inner_model is not None
        else None
    )
    lm_head = getattr(model, "lm_head", None)

    if embed_tokens is None or not isinstance(embed_tokens, torch.nn.Embedding):
        violations.append(f"model.model.embed_tokens missing or not nn.Embedding: {embed_tokens!r}")
    elif embed_tokens.weight.dtype != torch.bfloat16:
        violations.append(
            f"model.model.embed_tokens.weight.dtype={embed_tokens.weight.dtype}, expected bfloat16"
        )

    if embed_ple is None or not isinstance(embed_ple, torch.nn.Embedding):
        violations.append(
            f"model.model.embed_tokens_per_layer missing or not nn.Embedding: {embed_ple!r}"
        )
    elif embed_ple.weight.dtype != torch.bfloat16:
        violations.append(
            f"model.model.embed_tokens_per_layer.weight.dtype={embed_ple.weight.dtype}, "
            "expected bfloat16"
        )

    lm_head_tied = False
    if lm_head is None or type(lm_head) is not torch.nn.Linear:
        violations.append(
            f"model.lm_head must be exact torch.nn.Linear (got {type(lm_head).__name__})"
        )
    else:
        if lm_head.weight.dtype != torch.bfloat16:
            violations.append(
                f"model.lm_head.weight.dtype={lm_head.weight.dtype}, expected bfloat16"
            )
        if embed_tokens is not None and hasattr(embed_tokens, "weight"):
            lm_head_tied = int(lm_head.weight.data_ptr()) == int(embed_tokens.weight.data_ptr())
            if not lm_head_tied:
                violations.append(
                    "model.lm_head.weight is NOT tied to model.model.embed_tokens.weight "
                    f"(data_ptr {lm_head.weight.data_ptr()} != {embed_tokens.weight.data_ptr()})"
                )

    if ple_model_proj is None or type(ple_model_proj) is not torch.nn.Linear:
        violations.append(
            "model.model.per_layer_model_projection must be exact torch.nn.Linear "
            f"(got {type(ple_model_proj).__name__})"
        )
    elif ple_model_proj.weight.dtype != torch.bfloat16:
        violations.append(
            "model.model.per_layer_model_projection.weight.dtype="
            f"{ple_model_proj.weight.dtype}, expected bfloat16"
        )

    # 3. Exhaustive scan of every Linear & Embedding module in named_modules().
    module_dtype_counts: dict[str, int] = {}
    counts: dict[str, int] = {
        "embed_bf16": 0,
        "lm_head_bf16": 0,
        "ple_model_projection_bf16": 0,
        "ple_input_gate_bf16": 0,
        "ple_projection_bf16": 0,
        "ple_total_bf16": 0,
        "attn_total": 0,
        "attn_quantized": 0,
        "mlp_total": 0,
        "mlp_quantized": 0,
        "unexpected_quantized": 0,
        "other_linears": 0,
    }

    for full_name, mod in model.named_modules():
        if not full_name:
            continue
        is_linear = isinstance(mod, torch.nn.Linear)
        is_embed = isinstance(mod, torch.nn.Embedding)
        if not is_linear and not is_embed:
            continue

        leaf = full_name.rsplit(".", 1)[-1]
        cls_name = type(mod).__name__
        w_dtype = (
            str(mod.weight.dtype) if hasattr(mod, "weight") and mod.weight is not None else "?"
        )
        bucket_key = f"{leaf}|{cls_name}|{w_dtype}"
        module_dtype_counts[bucket_key] = module_dtype_counts.get(bucket_key, 0) + 1

        is_bnb8 = bnb_linear8 is not None and isinstance(mod, bnb_linear8)
        is_bnb4 = bnb_linear4 is not None and isinstance(mod, bnb_linear4)
        is_any_bnb = is_bnb8 or is_bnb4 or cls_name in {"Linear8bitLt", "Linear4bit"}
        is_exact_linear = type(mod) is torch.nn.Linear

        if is_embed:
            if mod.weight.dtype == torch.bfloat16:
                counts["embed_bf16"] += 1
            else:
                violations.append(f"Embedding {full_name!r} has dtype {w_dtype}, expected bfloat16")
            continue

        if leaf == "lm_head":
            if is_exact_linear and mod.weight.dtype == torch.bfloat16:
                counts["lm_head_bf16"] += 1
            continue

        if leaf in PLE_LINEAR_NAMES:
            if not is_exact_linear or mod.weight.dtype != torch.bfloat16:
                violations.append(
                    f"PLE linear {full_name!r} must be exact nn.Linear bfloat16 "
                    f"(got {cls_name}, dtype={w_dtype})"
                )
            else:
                counts["ple_total_bf16"] += 1
                if leaf == "per_layer_model_projection":
                    counts["ple_model_projection_bf16"] += 1
                elif leaf == "per_layer_input_gate":
                    counts["ple_input_gate_bf16"] += 1
                elif leaf == "per_layer_projection":
                    counts["ple_projection_bf16"] += 1
            continue

        if leaf in QUANT_TARGET_LINEAR_NAMES:
            is_attn = leaf in ATTN_LINEAR_NAMES
            if is_attn:
                counts["attn_total"] += 1
            else:
                counts["mlp_total"] += 1

            if quant_mode == "bf16":
                if not is_exact_linear or mod.weight.dtype != torch.bfloat16:
                    violations.append(
                        f"bf16 target {full_name!r} must be exact nn.Linear bfloat16 "
                        f"(got {cls_name}, dtype={w_dtype})"
                    )
            elif quant_mode == "int8":
                if not is_bnb8:
                    violations.append(
                        f"int8 target {full_name!r} must be Linear8bitLt (got {cls_name})"
                    )
                else:
                    if is_attn:
                        counts["attn_quantized"] += 1
                    else:
                        counts["mlp_quantized"] += 1
            elif quant_mode == "nf4":
                if not is_bnb4:
                    violations.append(
                        f"nf4 target {full_name!r} must be Linear4bit (got {cls_name})"
                    )
                else:
                    qtype = getattr(mod.weight, "quant_type", None)
                    if qtype is not None and str(qtype) != "nf4":
                        violations.append(
                            f"nf4 target {full_name!r} has quant_type={qtype!r}, expected 'nf4'"
                        )
                    if is_attn:
                        counts["attn_quantized"] += 1
                    else:
                        counts["mlp_quantized"] += 1
            continue

        counts["other_linears"] += 1
        if is_any_bnb:
            counts["unexpected_quantized"] += 1
            violations.append(
                f"Unexpected quantized linear outside attn/MLP: {full_name!r} ({cls_name})"
            )

    if counts["ple_total_bf16"] != expected_ple_total:
        violations.append(
            f"Expected {expected_ple_total} bfloat16 PLE linears "
            f"(1 + 2*{num_layers}), found {counts['ple_total_bf16']}"
        )
    if counts["mlp_total"] != 3 * num_layers:
        violations.append(
            f"Expected {3 * num_layers} MLP linears (3*{num_layers}), found {counts['mlp_total']}"
        )
    if counts["attn_total"] < 2 * num_layers:
        violations.append(
            f"Expected at least {2 * num_layers} attention linears, found {counts['attn_total']}"
        )

    audit_report = {
        "quant_mode": quant_mode,
        "passed": len(violations) == 0,
        "violations": violations,
        "n_params_checked": n_params_checked,
        "param_devices": param_devices,
        "all_params_on_cuda0": (
            list(param_devices.keys()) == ["cuda:0"] if require_cuda else True
        ),
        "expected_num_layers": num_layers,
        "expected_ple_linears": expected_ple_total,
        "embed_tokens_dtype": (
            str(embed_tokens.weight.dtype) if embed_tokens is not None else None
        ),
        "embed_tokens_per_layer_dtype": (
            str(embed_ple.weight.dtype) if embed_ple is not None else None
        ),
        "lm_head_class": type(lm_head).__name__ if lm_head is not None else None,
        "lm_head_dtype": str(lm_head.weight.dtype) if lm_head is not None else None,
        "lm_head_tied_to_embed_tokens": bool(lm_head_tied),
        "counts": counts,
        "module_dtype_counts": dict(sorted(module_dtype_counts.items())),
    }
    if violations:
        raise RuntimeError(
            f"Post-load quantization audit FAILED for {quant_mode!r}: "
            + "; ".join(violations[:10])
        )
    return audit_report


# ---------------------------------------------------------------------------
# Pure-NumPy 2026 Quantization Metrics (ZERO global absolute-expr Pearson!)
# ---------------------------------------------------------------------------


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
    """Return ``(rbo_normalized, rbo_raw)`` (Webber et al., 2010) up to ``depth``.

    - ``rbo_raw`` = ``(1 - p) * sum_{d=1..D} p^{d-1} * |A_{1:d} ∩ B_{1:d}| / d``
      (exact truncated sum from ``SCIENTIFIC_METHODOLOGY.md`` §4.3; identical
      lists of length ``D=50`` yield ``1 - 0.9^50 = 0.994846``).
    - ``rbo_normalized`` = ``rbo_raw / (1 - p^D)`` (identical non-empty lists
      yield exactly ``1.0``).
    """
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
    """Compute 1-indexed average ranks with tie handling in pure NumPy."""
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
    """Pure-NumPy Pearson correlation returning ``0.0`` on zero variance (never NaN)."""
    if x.size < 2 or y.size < 2:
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
    """Pure-NumPy Spearman correlation returning ``0.0`` on zero variance (never NaN)."""
    if x.size < 2 or y.size < 2:
        return 0.0
    return _safe_pearson(
        _average_ranks(np.asarray(x, dtype=np.float64)),
        _average_ranks(np.asarray(y, dtype=np.float64)),
    )


def compute_greedy_fidelity(
    ref_record: Mapping[str, Any],
    q_record: Mapping[str, Any],
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> dict[str, Any]:
    """Compare greedy 128-token head/PLE fidelity between quantized and ``bf16`` outputs."""
    ref_ids = [int(x) for x in (ref_record.get("token_ids") or [])]
    q_ids = [int(x) for x in (q_record.get("token_ids") or [])]
    min_tok = min(len(ref_ids), len(q_ids))
    prefix_tok = 0
    while prefix_tok < min_tok and ref_ids[prefix_tok] == q_ids[prefix_tok]:
        prefix_tok += 1
    pos_agree = (
        sum(1 for i in range(min_tok) if ref_ids[i] == q_ids[i]) / float(min_tok)
        if min_tok > 0
        else 0.0
    )

    ref_signed = parse_and_dedup_stage1_ordered(str(ref_record.get("raw_text") or ""), valid_genes)
    q_signed = parse_and_dedup_stage1_ordered(str(q_record.get("raw_text") or ""), valid_genes)
    min_gene = min(len(ref_signed), len(q_signed))
    prefix_gene = 0
    while prefix_gene < min_gene and ref_signed[prefix_gene] == q_signed[prefix_gene]:
        prefix_gene += 1

    rbo_norm, rbo_raw = rank_biased_overlap_both(q_signed, ref_signed, p=0.9, depth=50)
    jacc50 = signed_jaccard(q_signed, ref_signed, top_k=50)
    return {
        "branch": str(ref_record.get("branch", "")),
        "name": str(ref_record.get("name", "")),
        "ref_n_token_ids": len(ref_ids),
        "q_n_token_ids": len(q_ids),
        "exact_prefix_match_tokens": int(prefix_tok),
        "exact_prefix_match_ratio": float(prefix_tok / min_tok) if min_tok > 0 else 0.0,
        "token_position_agreement": float(pos_agree),
        "ref_n_signed_genes": len(ref_signed),
        "q_n_signed_genes": len(q_signed),
        "exact_prefix_match_genes": int(prefix_gene),
        "top50_signed_jaccard": float(jacc50),
        "top50_rbo_09_norm": float(rbo_norm),
        "top50_rbo_09_raw": float(rbo_raw),
    }


def compute_pds_matrix(
    q_matrix: np.ndarray,
    ref_matrix: np.ndarray,
    *,
    metric: str = "l1",
) -> dict[str, Any]:
    """Compute Perturbation Discrimination Score (PDS) with 1-indexed tie-aware midranks.

    For each row ``i in 0..K-1``:
        ``PDS(i) = 1 - (rank_1idx(d(Q_i, R_i) among {d(Q_i, R_j)}_{j=0..K-1}) - 1) / (K - 1)``

    Guaranteed invariants:
    - Exact match (``Q == R`` with distinct rows): ``PDS = 1.0``.
    - Collapsed zero-residual model (``Q == 0``): ``PDS = 0.500`` exactly under BOTH
      ``l1`` and ``cosine`` distances!
    """
    q = np.asarray(q_matrix, dtype=np.float64)
    r = np.asarray(ref_matrix, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape != r.shape:
        raise ValueError(f"q_matrix and ref_matrix must share 2D shape (got {q.shape}, {r.shape})")
    k = int(q.shape[0])
    if k < 2:
        raise ValueError(f"PDS requires at least 2 perturbations (got {k})")

    if metric == "l1":
        # (K, K) pairwise L1 distances computed row-by-row to bound peak memory.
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

    return {
        "n_perturbations": k,
        "metric": metric,
        "mean_pds": float(np.mean(pds_vals)),
        "median_pds": float(np.median(pds_vals)),
        "std_pds": float(np.std(pds_vals)),
        "top1_accuracy": float(top1_hits / k),
        "mean_rank": float(np.mean(ranks)),
        "per_perturbation_pds": [float(v) for v in pds_vals],
    }


def compute_stratified_pds(
    q_by_stratum: Mapping[str, np.ndarray],
    ref_by_stratum: Mapping[str, np.ndarray],
    *,
    center_stratum_mean: bool = False,
) -> dict[str, Any]:
    """Compute decontaminated intra-stratum PDS (``L1`` and ``1 - cos``) and weighted mean."""
    per_stratum: dict[str, dict[str, Any]] = {}
    total_n = 0
    weighted_l1 = 0.0
    weighted_cos = 0.0
    weighted_top1_l1 = 0.0
    weighted_top1_cos = 0.0

    for stratum in sorted(ref_by_stratum.keys()):
        q_mat = np.asarray(q_by_stratum[stratum], dtype=np.float64)
        r_mat = np.asarray(ref_by_stratum[stratum], dtype=np.float64)
        if center_stratum_mean:
            q_eval = q_mat - np.mean(q_mat, axis=0, keepdims=True)
            r_eval = r_mat - np.mean(r_mat, axis=0, keepdims=True)
        else:
            q_eval = q_mat
            r_eval = r_mat

        l1_res = compute_pds_matrix(q_eval, r_eval, metric="l1")
        cos_res = compute_pds_matrix(q_eval, r_eval, metric="cosine")
        n_s = int(r_eval.shape[0])
        total_n += n_s
        weighted_l1 += n_s * float(l1_res["mean_pds"])
        weighted_cos += n_s * float(cos_res["mean_pds"])
        weighted_top1_l1 += n_s * float(l1_res["top1_accuracy"])
        weighted_top1_cos += n_s * float(cos_res["top1_accuracy"])

        per_stratum[stratum] = {
            "n_perturbations": n_s,
            "pds_l1": float(l1_res["mean_pds"]),
            "pds_l1_median": float(l1_res["median_pds"]),
            "pds_l1_top1_accuracy": float(l1_res["top1_accuracy"]),
            "pds_cosine": float(cos_res["mean_pds"]),
            "pds_cosine_median": float(cos_res["median_pds"]),
            "pds_cosine_top1_accuracy": float(cos_res["top1_accuracy"]),
        }

    return {
        "n_perturbations_total": int(total_n),
        "center_stratum_mean": bool(center_stratum_mean),
        "weighted_mean_pds_l1": float(weighted_l1 / total_n) if total_n > 0 else 0.0,
        "weighted_mean_pds_cosine": float(weighted_cos / total_n) if total_n > 0 else 0.0,
        "weighted_top1_accuracy_l1": float(weighted_top1_l1 / total_n) if total_n > 0 else 0.0,
        "weighted_top1_accuracy_cosine": float(weighted_top1_cos / total_n) if total_n > 0 else 0.0,
        "per_stratum": per_stratum,
    }


def _select_top_k_per_polarity_indices(
    w_bar: Mapping[str, float],
    gene_to_idx: Mapping[str, int],
    *,
    top_k_per_sign: int = 150,
) -> tuple[list[int], list[int]]:
    """Return ``(pos_indices, neg_indices)`` for top-K positive and negative genes in ``w_bar``."""
    pos = [
        (gene_to_idx[g.upper()], float(v))
        for g, v in w_bar.items()
        if g.upper() in gene_to_idx and math.isfinite(v) and v > 0.0
    ]
    neg = [
        (gene_to_idx[g.upper()], float(v))
        for g, v in w_bar.items()
        if g.upper() in gene_to_idx and math.isfinite(v) and v < 0.0
    ]
    pos.sort(key=lambda kv: (-kv[1], kv[0]))
    neg.sort(key=lambda kv: (kv[1], kv[0]))
    return [i for i, _ in pos[:top_k_per_sign]], [i for i, _ in neg[:top_k_per_sign]]


def compute_perturbation_delta_and_des_metrics(
    *,
    q_residual_delta: np.ndarray,
    ref_residual_delta: np.ndarray,
    q_lfc: np.ndarray,
    ref_lfc: np.ndarray,
    q_w_bar: Mapping[str, float],
    ref_w_bar: Mapping[str, float],
    gene_vocab: Sequence[str],
    top_n_per_polarity: int = 150,
) -> dict[str, float]:
    """Compute DES, delta-Pearson, and delta-Spearman strictly on delta & LFC vectors.

    NEVER computes absolute-expression Pearson. Evaluates both ``residual_delta`` and
    ``predicted_lfc`` over:
    - ``full_vocab`` (all genes in context vocab)
    - ``ref_emitted_degs`` (all genes emitted in ``bf16_ref`` consensus Stage 1)
    - ``ref_top150_per_polarity`` (top-150 up + top-150 down of ``bf16_ref`` Stage 1)
    """
    q_res = np.asarray(q_residual_delta, dtype=np.float64)
    r_res = np.asarray(ref_residual_delta, dtype=np.float64)
    q_l = np.asarray(q_lfc, dtype=np.float64)
    r_l = np.asarray(ref_lfc, dtype=np.float64)

    gene_to_idx = {str(g).upper(): idx for idx, g in enumerate(gene_vocab)}
    q_w_in_vocab = {g.upper(): float(v) for g, v in q_w_bar.items() if g.upper() in gene_to_idx}
    r_w_in_vocab = {g.upper(): float(v) for g, v in ref_w_bar.items() if g.upper() in gene_to_idx}

    emitted_idx = np.asarray(
        sorted(gene_to_idx[g] for g, v in r_w_in_vocab.items() if v != 0.0),
        dtype=np.int64,
    )
    ref_pos150, ref_neg150 = _select_top_k_per_polarity_indices(
        r_w_in_vocab, gene_to_idx, top_k_per_sign=top_n_per_polarity
    )
    q_pos150, q_neg150 = _select_top_k_per_polarity_indices(
        q_w_in_vocab, gene_to_idx, top_k_per_sign=top_n_per_polarity
    )
    top150_idx = np.asarray(ref_pos150 + ref_neg150, dtype=np.int64)

    # DES: signed directional recovery & signed DEG Jaccard (emitted and top-150/polarity).
    ref_signed_all = {
        f"+{g}" if v > 0.0 else f"-{g}" for g, v in r_w_in_vocab.items() if v != 0.0
    }
    q_signed_all = {
        f"+{g}" if v > 0.0 else f"-{g}" for g, v in q_w_in_vocab.items() if v != 0.0
    }
    des_stage1_dir_rec = (
        float(len(ref_signed_all & q_signed_all) / len(ref_signed_all))
        if ref_signed_all
        else 0.0
    )
    union_all = ref_signed_all | q_signed_all
    des_stage1_signed_jaccard = (
        float(len(ref_signed_all & q_signed_all) / len(union_all)) if union_all else 0.0
    )

    ref_signed_150 = {f"+{i}" for i in ref_pos150} | {f"-{i}" for i in ref_neg150}
    q_signed_150 = {f"+{i}" for i in q_pos150} | {f"-{i}" for i in q_neg150}
    des_top150_dir_rec = (
        float(len(ref_signed_150 & q_signed_150) / len(ref_signed_150))
        if ref_signed_150
        else 0.0
    )
    union_150 = ref_signed_150 | q_signed_150
    des_top150_signed_jaccard = (
        float(len(ref_signed_150 & q_signed_150) / len(union_150)) if union_150 else 0.0
    )

    # Stage 2 residual_delta & predicted_lfc directional recovery on ref emitted DEGs.
    if emitted_idx.size > 0:
        r_res_e = r_res[emitted_idx]
        q_res_e = q_res[emitted_idx]
        nonzero_res = np.abs(r_res_e) > 1e-6
        des_res_dir_rec = (
            float(np.mean(np.sign(q_res_e[nonzero_res]) == np.sign(r_res_e[nonzero_res])))
            if bool(np.any(nonzero_res))
            else 0.0
        )
        r_l_e = r_l[emitted_idx]
        q_l_e = q_l[emitted_idx]
        nonzero_l = np.abs(r_l_e) > 1e-6
        des_lfc_dir_rec = (
            float(np.mean(np.sign(q_l_e[nonzero_l]) == np.sign(r_l_e[nonzero_l])))
            if bool(np.any(nonzero_l))
            else 0.0
        )
    else:
        des_res_dir_rec = 0.0
        des_lfc_dir_rec = 0.0

    # Stage 1 ordinal metrics on consensus w_bar.
    ref_ranked = consensus_to_ranked_signed_tokens(r_w_in_vocab)
    q_ranked = consensus_to_ranked_signed_tokens(q_w_in_vocab)
    rbo50_norm, rbo50_raw = rank_biased_overlap_both(q_ranked, ref_ranked, p=0.9, depth=50)
    jacc50 = signed_jaccard(q_ranked, ref_ranked, top_k=50)
    jacc150 = signed_jaccard(q_ranked, ref_ranked, top_k=150)

    union_s1_genes = sorted(set(r_w_in_vocab.keys()) | set(q_w_in_vocab.keys()))
    if len(union_s1_genes) >= 2:
        w_r_arr = np.array([r_w_in_vocab.get(g, 0.0) for g in union_s1_genes], dtype=np.float64)
        w_q_arr = np.array([q_w_in_vocab.get(g, 0.0) for g in union_s1_genes], dtype=np.float64)
        w_bar_pearson = _safe_pearson(w_q_arr, w_r_arr)
        w_bar_spearman = _safe_spearman(w_q_arr, w_r_arr)
    else:
        w_bar_pearson = 0.0
        w_bar_spearman = 0.0

    return {
        # Stage 1 ordinal fidelity
        "top50_signed_jaccard": float(jacc50),
        "top50_rbo_09_norm": float(rbo50_norm),
        "top50_rbo_09_raw": float(rbo50_raw),
        "top150_signed_jaccard": float(jacc150),
        "w_bar_pearson": float(w_bar_pearson),
        "w_bar_spearman": float(w_bar_spearman),
        # DES metrics
        "des_stage1_directional_recovery": float(des_stage1_dir_rec),
        "des_stage1_signed_deg_jaccard": float(des_stage1_signed_jaccard),
        "des_top150_directional_recovery": float(des_top150_dir_rec),
        "des_top150_signed_deg_jaccard": float(des_top150_signed_jaccard),
        "des_residual_delta_directional_recovery": float(des_res_dir_rec),
        "des_predicted_lfc_directional_recovery": float(des_lfc_dir_rec),
        # Delta correlations on residual_delta (primary decontaminated Stage 2 vector)
        "residual_delta_pearson_full": _safe_pearson(q_res, r_res),
        "residual_delta_spearman_full": _safe_spearman(q_res, r_res),
        "residual_delta_pearson_emitted_degs": (
            _safe_pearson(q_res[emitted_idx], r_res[emitted_idx])
            if emitted_idx.size >= 2
            else 0.0
        ),
        "residual_delta_spearman_emitted_degs": (
            _safe_spearman(q_res[emitted_idx], r_res[emitted_idx])
            if emitted_idx.size >= 2
            else 0.0
        ),
        "residual_delta_pearson_top150": (
            _safe_pearson(q_res[top150_idx], r_res[top150_idx]) if top150_idx.size >= 2 else 0.0
        ),
        "residual_delta_spearman_top150": (
            _safe_spearman(q_res[top150_idx], r_res[top150_idx]) if top150_idx.size >= 2 else 0.0
        ),
        # Delta correlations on predicted_lfc (y_hat - ctrl)
        "predicted_lfc_pearson_full": _safe_pearson(q_l, r_l),
        "predicted_lfc_spearman_full": _safe_spearman(q_l, r_l),
        "predicted_lfc_pearson_emitted_degs": (
            _safe_pearson(q_l[emitted_idx], r_l[emitted_idx]) if emitted_idx.size >= 2 else 0.0
        ),
        "predicted_lfc_spearman_emitted_degs": (
            _safe_spearman(q_l[emitted_idx], r_l[emitted_idx]) if emitted_idx.size >= 2 else 0.0
        ),
        "predicted_lfc_pearson_top150": (
            _safe_pearson(q_l[top150_idx], r_l[top150_idx]) if top150_idx.size >= 2 else 0.0
        ),
        "predicted_lfc_spearman_top150": (
            _safe_spearman(q_l[top150_idx], r_l[top150_idx]) if top150_idx.size >= 2 else 0.0
        ),
    }


def compute_smoke_cost_projections(
    smoke_configs: Mapping[str, Mapping[str, Any]],
    *,
    gpu: str = DEFAULT_GPU,
    n_tahoe_perts: int = 25,
    n_k562_perts: int = 25,
    max_new_tokens: int = MAX_NEW_TOKENS,
    container_startup_overhead_sec: float = CONTAINER_STARTUP_OVERHEAD_SEC,
    budget_cap_usd: float = HARD_BUDGET_CAP_USD,
) -> dict[str, Any]:
    """Project worst-case static 4,096-step GPU-hours & gross USD for ``n_repeats = 1, 2, 3``.

    Uses exact measured fixed container overhead (``model_load_time_s + 30 s`` cached
    cold-start per container) rather than an arbitrary percentage multiplier:
    - ``bf16_ref`` + ``bf16_ceiling`` run sequentially in ONE warm ``bf16`` container
      (2x generation batches, 1x model load + startup).
    - ``int8`` and ``nf4`` each run 1x generation batches + 1x model load + startup.
    - Separate ``tahoe_native`` (25 perts) and ``k562_aligned`` (25 perts) batches.
    """
    hourly_usd = float(GPU_HOURLY_USD.get(gpu, GPU_HOURLY_USD[DEFAULT_GPU]))
    projections_by_n: dict[str, dict[str, Any]] = {}

    for n_rep in (1, 2, 3):
        per_container: dict[str, dict[str, Any]] = {}
        total_gpu_sec = 0.0
        all_available = True

        for q_mode in QUANT_MODES:
            cfg = smoke_configs.get(q_mode)
            if not cfg or cfg.get("status") != "ok" or not cfg.get("throughput_probe"):
                all_available = False
                continue
            probe = cfg["throughput_probe"]
            run_bs = int(probe["recommended_run_batch_size"])
            sec_per_step = float(probe["sec_per_step"])
            prefill_sec = float(probe["prefill_sec"])
            load_sec = float(cfg.get("model_load_time_s", 15.0))
            n_config_runs = 2 if q_mode == "bf16" else 1  # bf16_ref + bf16_ceiling

            tahoe_batches = math.ceil((n_tahoe_perts * n_rep) / float(run_bs))
            k562_batches = math.ceil((n_k562_perts * n_rep) / float(run_bs))
            total_batches = n_config_runs * (tahoe_batches + k562_batches)

            worst_batch_sec = prefill_sec + float(max_new_tokens) * sec_per_step
            container_sec = (
                load_sec
                + float(container_startup_overhead_sec)
                + total_batches * worst_batch_sec
            )
            container_usd = (container_sec / 3600.0) * hourly_usd
            total_gpu_sec += container_sec

            per_container[q_mode] = {
                "n_config_runs": n_config_runs,
                "run_batch_size": run_bs,
                "tahoe_batches_per_config": tahoe_batches,
                "k562_batches_per_config": k562_batches,
                "total_batches": total_batches,
                "model_load_time_s": float(load_sec),
                "container_startup_overhead_sec": float(container_startup_overhead_sec),
                "worst_case_batch_sec": float(worst_batch_sec),
                "projected_gpu_seconds": float(container_sec),
                "projected_gpu_hours": float(container_sec / 3600.0),
                "projected_gross_usd": float(container_usd),
            }

        total_gpu_hours = total_gpu_sec / 3600.0
        total_gross_usd = total_gpu_hours * hourly_usd
        projections_by_n[str(n_rep)] = {
            "n_repeats": n_rep,
            "all_configs_available": all_available,
            "total_projected_gpu_seconds": float(total_gpu_sec),
            "total_projected_gpu_hours": float(total_gpu_hours),
            "total_projected_gross_usd": float(total_gross_usd),
            "within_budget_cap": bool(all_available and total_gross_usd <= budget_cap_usd),
            "per_container": per_container,
        }

    p3 = projections_by_n["3"]
    p2 = projections_by_n["2"]
    missing_cfgs = [
        m
        for m in QUANT_MODES
        if not smoke_configs.get(m)
        or smoke_configs[m].get("status") != "ok"
        or not smoke_configs[m].get("throughput_probe")
    ]
    if missing_cfgs:
        rec_n: int | None = None
        budget_status = "incomplete_smoke"
        rationale = (
            f"INCOMPLETE SMOKE: missing passing throughput probe for {missing_cfgs}. "
            f"Partial n=2 sum=${p2['total_projected_gross_usd']:.2f}, "
            f"n=3 sum=${p3['total_projected_gross_usd']:.2f}. "
            "Do NOT launch --stage run until all 3 configs pass."
        )
    elif p3["total_projected_gross_usd"] <= RECOMMEND_N3_MAX_USD:
        rec_n = 3
        budget_status = "pass"
        rationale = (
            f"Recommended n_repeats=3: worst-case static 4096-step projection is "
            f"${p3['total_projected_gross_usd']:.2f} <= ${RECOMMEND_N3_MAX_USD:.2f} "
            f"(hard cap ${budget_cap_usd:.2f})."
        )
    elif p2["total_projected_gross_usd"] <= min(RECOMMEND_N2_MAX_USD, budget_cap_usd):
        rec_n = 2
        budget_status = "pass"
        rationale = (
            f"Recommended n_repeats=2: n=3 worst-case projection "
            f"(${p3['total_projected_gross_usd']:.2f}) exceeds ${RECOMMEND_N3_MAX_USD:.2f}, "
            f"while n=2 worst-case projection is ${p2['total_projected_gross_usd']:.2f} <= "
            f"${min(RECOMMEND_N2_MAX_USD, budget_cap_usd):.2f} (hard cap ${budget_cap_usd:.2f})."
        )
    else:
        rec_n = None
        budget_status = "exceeds_cap"
        rationale = (
            f"BUDGET CHECK FAILED: n=2 worst-case projection "
            f"(${p2['total_projected_gross_usd']:.2f}) exceeds "
            f"${min(RECOMMEND_N2_MAX_USD, budget_cap_usd):.2f} "
            f"(hard cap ${budget_cap_usd:.2f}). Do NOT launch --stage run without review."
        )

    return {
        "gpu": gpu,
        "gpu_hourly_usd": hourly_usd,
        "max_new_tokens_worst_case": int(max_new_tokens),
        "container_startup_overhead_sec": float(container_startup_overhead_sec),
        "hard_budget_cap_usd": float(budget_cap_usd),
        "budget_status": budget_status,
        "recommended_n_repeats": rec_n,
        "rationale": rationale,
        "by_n_repeats": projections_by_n,
    }


def evaluate_gate5_decision(
    metrics_by_config: Mapping[str, Mapping[str, Any]],
    *,
    smoke_summary: Mapping[str, Any] | None = None,
    min_retention_ratio: float = 0.90,
    literal_rbo_threshold: float = 0.75,
) -> dict[str, Any]:
    """Evaluate Gate 5 under literal ``DEVELOPMENT_PLAN.md`` §2.2 and relative ceiling rules."""
    ceiling = metrics_by_config["bf16_ceiling"]
    ceil_pds_l1 = float(ceiling["primary_pds_residual_delta"]["weighted_mean_pds_l1"])
    ceil_pds_cos = float(ceiling["primary_pds_residual_delta"]["weighted_mean_pds_cosine"])
    ceil_rbo = float(ceiling["stage1_ordinal"]["top50_rbo_09_norm_mean"])
    ceil_delta_sp = float(
        ceiling["delta_and_des"]["residual_delta_spearman_emitted_degs_mean"]
    )

    def _ratio(val: float, denom: float) -> float:
        if denom <= 0.0:
            return 0.0
        return float(val / denom)

    evaluations: dict[str, dict[str, Any]] = {}
    greedy_by_mode = (smoke_summary or {}).get("greedy_comparison_vs_bf16") or {}

    for q_mode in ("int8", "nf4"):
        if q_mode not in metrics_by_config:
            continue
        m = metrics_by_config[q_mode]
        pds_l1 = float(m["primary_pds_residual_delta"]["weighted_mean_pds_l1"])
        pds_cos = float(m["primary_pds_residual_delta"]["weighted_mean_pds_cosine"])
        rbo_norm = float(m["stage1_ordinal"]["top50_rbo_09_norm_mean"])
        delta_sp = float(m["delta_and_des"]["residual_delta_spearman_emitted_degs_mean"])

        pds_l1_ratio = _ratio(pds_l1, ceil_pds_l1)
        pds_cos_ratio = _ratio(pds_cos, ceil_pds_cos)
        rbo_ratio = _ratio(rbo_norm, ceil_rbo)
        delta_sp_ratio = _ratio(delta_sp, ceil_delta_sp)

        passes_literal_pds = pds_l1 >= (min_retention_ratio * ceil_pds_l1)
        passes_literal_rbo = rbo_norm >= literal_rbo_threshold
        passes_literal = bool(passes_literal_pds and passes_literal_rbo)

        passes_relative = bool(
            pds_l1_ratio >= min_retention_ratio
            and rbo_ratio >= min_retention_ratio
            and delta_sp_ratio >= min_retention_ratio
        )

        evaluations[q_mode] = {
            "primary_pds_l1": pds_l1,
            "primary_pds_cosine": pds_cos,
            "top50_rbo_09_norm": rbo_norm,
            "residual_delta_spearman_emitted_degs": delta_sp,
            "pds_l1_retention_vs_ceiling": pds_l1_ratio,
            "pds_cosine_retention_vs_ceiling": pds_cos_ratio,
            "rbo_retention_vs_ceiling": rbo_ratio,
            "delta_spearman_retention_vs_ceiling": delta_sp_ratio,
            "passes_literal_pds": bool(passes_literal_pds),
            "passes_literal_rbo": bool(passes_literal_rbo),
            "passes_literal_gate5": passes_literal,
            "passes_relative_ceiling_gate": passes_relative,
            "greedy_smoke_concordance": greedy_by_mode.get(q_mode),
        }

    def _pick(key: str) -> str:
        if evaluations.get("nf4", {}).get(key):
            return "nf4"
        if evaluations.get("int8", {}).get(key):
            return "int8"
        return "bf16_only"

    literal_rec = _pick("passes_literal_gate5")
    relative_rec = _pick("passes_relative_ceiling_gate")
    ceiling_below_literal_rbo = ceil_rbo < literal_rbo_threshold

    ceil_crispr_rbo = (
        ceiling.get("stage1_ordinal", {})
        .get("per_stratum", {})
        .get("k562_crispr", {})
        .get("top50_rbo_09_norm_mean")
    )
    nf4_crispr_rbo = (
        metrics_by_config.get("nf4", {})
        .get("stage1_ordinal", {})
        .get("per_stratum", {})
        .get("k562_crispr", {})
        .get("top50_rbo_09_norm_mean")
    )
    crispr_caveat = ""
    if (
        relative_rec == "nf4"
        and isinstance(ceil_crispr_rbo, (int, float))
        and isinstance(nf4_crispr_rbo, (int, float))
        and ceil_crispr_rbo > 0.0
        and (float(nf4_crispr_rbo) / float(ceil_crispr_rbo)) < min_retention_ratio
    ):
        nf4_c_ret = float(nf4_crispr_rbo) / float(ceil_crispr_rbo)
        greedy_nf4_abl1 = next(
            (
                p.get("top50_rbo_09_norm")
                for p in (greedy_by_mode.get("nf4") or {}).get("per_prompt", [])
                if p.get("branch") == "k562_crispr"
            ),
            None,
        )
        greedy_int8_abl1 = next(
            (
                p.get("top50_rbo_09_norm")
                for p in (greedy_by_mode.get("int8") or {}).get("per_prompt", [])
                if p.get("branch") == "k562_crispr"
            ),
            None,
        )
        greedy_note = (
            f" (greedy ABL1 RBO={float(greedy_nf4_abl1):.3f} vs int8={float(greedy_int8_abl1):.3f})"
            if isinstance(greedy_nf4_abl1, (int, float))
            and isinstance(greedy_int8_abl1, (int, float))
            else ""
        )
        crispr_caveat = (
            f" Caveat: on the k562_crispr stratum, nf4 shows ordinal-head dispersion "
            f"(Top-50 RBO_0.9={float(nf4_crispr_rbo):.4f}, {nf4_c_ret:.1%} of bf16 ceiling "
            f"{float(ceil_crispr_rbo):.4f}{greedy_note}); recommend nf4 as default local "
            f"small-molecule quantization (12-16 GB GPU) with mandatory BNB_SKIP_MODULES and "
            f"precision_warning, int8 for high-fidelity local CRISPRi, and bf16 for >=24 GB "
            f"or publication runs."
        )

    if ceiling_below_literal_rbo and literal_rec != relative_rec:
        rationale = (
            f"At official sampling temperature=0.7, the bf16-vs-bf16 stochastic ceiling "
            f"itself achieves Top-50 RBO_0.9={ceil_rbo:.4f} (< literal 0.75 threshold), "
            f"making literal RBO>=0.75 mathematically unattainable under stochastic sampling. "
            f"Literal Gate 5 yields {literal_rec!r}, whereas relative stochastic-ceiling "
            f"retention (>=90% of bf16 ceiling on PDS, RBO, and delta-Spearman) yields "
            f"{relative_rec!r}. See greedy_smoke_concordance for noise-free head/PLE fidelity."
            f"{crispr_caveat}"
        )
    else:
        rationale = (
            f"Literal Gate 5 recommendation={literal_rec!r}; relative stochastic-ceiling "
            f"recommendation={relative_rec!r} (bf16 ceiling: PDS_L1={ceil_pds_l1:.4f}, "
            f"RBO_0.9={ceil_rbo:.4f}, delta_Spearman={ceil_delta_sp:.4f}).{crispr_caveat}"
        )

    return {
        "stochastic_ceiling_bf16_vs_bf16": {
            "primary_pds_l1": ceil_pds_l1,
            "primary_pds_cosine": ceil_pds_cos,
            "top50_rbo_09_norm": ceil_rbo,
            "residual_delta_spearman_emitted_degs": ceil_delta_sp,
            "ceiling_below_literal_rbo_075": bool(ceiling_below_literal_rbo),
        },
        "thresholds": {
            "min_retention_ratio": float(min_retention_ratio),
            "literal_rbo_threshold": float(literal_rbo_threshold),
        },
        "evaluations": evaluations,
        "literal_gate5_recommendation": literal_rec,
        "relative_ceiling_recommendation": relative_rec,
        "recommended_local_quantization": relative_rec,
        "rationale": rationale,
    }


# ---------------------------------------------------------------------------
# Stage 1 (CPU, $0): Deterministic 50-Perturbation Panel Planner
# ---------------------------------------------------------------------------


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


def load_cellgemma_assets(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Load CellGemma controls, KG sentences, mean deltas, and Stage 2 NumPy decoders lazily."""
    from phenocel.index.alignment import load_controls_sample
    from phenocel.inference.decoder_numpy import NumPyExpressionDecoder

    def _resolve(rel_path: str) -> Path:
        if artifacts_dir is not None:
            candidate = artifacts_dir / rel_path
            if candidate.exists():
                return candidate
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(repo_id=MODEL_ID, filename=rel_path, revision=MODEL_REVISION)
        )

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


def select_gate5_panel(
    drugs_rows: Sequence[Mapping[str, Any]],
    crispr_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically select the stratified 50-perturbation Gate 5 panel.

    Composition:
    - 25 ``tahoe_solid`` drugs (``tahoe_native``): 5 EGFR/MAPK anchors + 5 B2/S1B
      anchors + 15 distinct-MoA ``core_clinical`` drugs evenly spaced across sorted MoAs.
    - 15 ``k562_drugs`` (``tahoe_renorm``): 10 Benchmark 2 drugs + 5 diverse distractors.
    - 10 ``k562_crispr`` (``k562_crispr``): 10 canonical Benchmark 2 CRISPRi targets.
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

    # 1. 25 tahoe_solid drugs.
    tahoe_selected: list[dict[str, Any]] = []
    used_pids: set[str] = set()
    used_moas: set[str] = set()
    for anchor_group in (PANEL_TAHOE_EGFR_MAPK_ANCHORS, PANEL_TAHOE_B2_S1B_ANCHORS):
        for key in anchor_group:
            if key not in drugs_by_key:
                raise KeyError(f"Gate 5 tahoe_solid anchor drug {key!r} not found in catalog")
            row = drugs_by_key[key]
            pid = str(row["perturbation_id"])
            if pid in used_pids:
                raise ValueError(f"Duplicate anchor drug in tahoe_solid panel: {key!r}")
            tahoe_selected.append(row)
            used_pids.add(pid)
            moa = row.get("moa")
            if isinstance(moa, str) and moa.strip():
                used_moas.add(moa.strip().lower())

    moa_rep: dict[str, dict[str, Any]] = {}
    sorted_drugs = sorted(
        drugs_rows,
        key=lambda r: (str(r.get("moa") or "").lower(), str(r["perturbation_id"])),
    )
    for row in sorted_drugs:
        pid = str(row["perturbation_id"])
        tier = str(row.get("inclusion_tier") or "core_clinical").strip().lower()
        moa_raw = row.get("moa")
        if (
            pid in used_pids
            or tier != "core_clinical"
            or not isinstance(moa_raw, str)
            or not moa_raw.strip()
        ):
            continue
        moa_key = moa_raw.strip().lower()
        if moa_key in used_moas or moa_key in moa_rep:
            continue
        moa_rep[moa_key] = dict(row)

    diverse_moas = sorted(moa_rep.keys())
    if len(diverse_moas) < PANEL_TAHOE_DIVERSE_COUNT:
        raise ValueError(
            f"Need at least {PANEL_TAHOE_DIVERSE_COUNT} distinct core_clinical MoAs for "
            f"tahoe_solid panel (found {len(diverse_moas)})"
        )
    raw_positions = np.linspace(0, len(diverse_moas) - 1, num=PANEL_TAHOE_DIVERSE_COUNT)
    chosen_indices: list[int] = []
    seen_idx: set[int] = set()
    for pos in raw_positions:
        idx = int(round(float(pos)))
        while idx in seen_idx and idx + 1 < len(diverse_moas):
            idx += 1
        seen_idx.add(idx)
        chosen_indices.append(idx)

    for idx in chosen_indices:
        chosen = moa_rep[diverse_moas[idx]]
        tahoe_selected.append(chosen)
        used_pids.add(str(chosen["perturbation_id"]))

    # 2. 15 k562_aligned drugs.
    k562_drugs_selected: list[dict[str, Any]] = []
    seen_k562_pids: set[str] = set()
    for key in PANEL_K562_B2_DRUGS + PANEL_K562_DISTRACTOR_DRUGS:
        if key not in drugs_by_key:
            raise KeyError(f"Gate 5 k562_aligned drug {key!r} not found in catalog")
        row = drugs_by_key[key]
        pid = str(row["perturbation_id"])
        if pid in seen_k562_pids:
            raise ValueError(f"Duplicate drug in k562_aligned panel: {key!r}")
        k562_drugs_selected.append(row)
        seen_k562_pids.add(pid)

    # 3. 10 k562_aligned CRISPRi knockdowns.
    k562_crispr_selected: list[dict[str, Any]] = []
    for gene in PANEL_K562_CRISPR_GENES:
        if gene not in crispr_by_gene:
            raise KeyError(f"Gate 5 k562_crispr gene {gene!r} not found in catalog")
        k562_crispr_selected.append(crispr_by_gene[gene])

    return {
        "tahoe_solid": tahoe_selected,
        "k562_drugs": k562_drugs_selected,
        "k562_crispr": k562_crispr_selected,
    }


def _load_s2b_length_hints(
    s2b_shards_dir: Path | None,
    target_hashes: AbstractSet[str],
) -> dict[str, int]:
    """Read S2B generated token lengths keyed by ``prompt_sha256`` for length-bucketed batching."""
    if s2b_shards_dir is None or not s2b_shards_dir.is_dir() or not target_hashes:
        return {}
    hints: dict[str, int] = {}
    for ctx_name in ("tahoe_solid", "k562_aligned"):
        ctx_dir = s2b_shards_dir / ctx_name
        if not ctx_dir.is_dir():
            continue
        for fp in sorted(ctx_dir.glob("shard_*.jsonl")):
            if fp.name.endswith("_skipped.jsonl"):
                continue
            for line in fp.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                sha = rec.get("prompt_sha256")
                if isinstance(sha, str) and sha in target_hashes and rec.get("error") is None:
                    toks = rec.get("generated_token_count")
                    if isinstance(toks, int) and not isinstance(toks, bool) and toks > 0:
                        hints[sha] = toks
    return hints


def plan_gate5_panel(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    s2b_templates_path: Path | None = DEFAULT_S2B_TEMPLATES_PATH,
    s2b_shards_dir: Path | None = DEFAULT_S2B_SHARDS_DIR,
    work_dir: Path = DEFAULT_WORK_DIR,
    artifacts_dir: Path | None = None,
    n_planned_repeats: int = MAX_PLANNED_REPEATS,
    concentration_um: float = CONCENTRATION_UM,
) -> dict[str, Any]:
    """Build ``panel_manifest.json`` + ``templates_subset.json`` and verify 100% SHA-256 parity."""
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
    panel = select_gate5_panel(drugs_rows, crispr_rows)
    assets = load_cellgemma_assets(artifacts_dir=artifacts_dir)
    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    kg_all = {str(k).upper(): str(v) for k, v in assets["kg_sentences"].items()}
    mean_deltas = assets["mean_deltas"]

    # Reuse S2B templates.json when available and cross-verify against live controls.
    s2b_tpl: dict[str, Any] | None = None
    if s2b_templates_path is not None and s2b_templates_path.is_file():
        s2b_tpl = json.loads(s2b_templates_path.read_text(encoding="utf-8"))
        tahoe_cells = [int(c) for c in s2b_tpl["tahoe_cell_indices"][:n_planned_repeats]]
        k562_cells = [int(c) for c in s2b_tpl["k562_cell_indices"][:n_planned_repeats]]
    else:
        tahoe_cells = select_control_cell_indices(tahoe_ds, n_planned_repeats, strategy="head")
        k562_cells = select_control_cell_indices(k562_ds, n_planned_repeats, strategy="head")

    alignment = build_gene_alignment_map(k562_ds.genes, tahoe_ds.genes)

    # Precompute control & baseline vectors for 100% PromptBuilder SHA-256 verification.
    cell_templates: dict[str, dict[str, str]] = {}
    ctrl_base_by_key: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}

    for c_idx in tahoe_cells:
        ctrl = tahoe_ds.expression_matrix[c_idx]
        base = compute_mean_shift_baseline(ctrl, tahoe_ds.genes, mean_deltas["tahoe"])
        tkey = f"tahoe_native_{c_idx}"
        cell_templates[tkey] = {
            "source_genes": format_top_genes(ctrl, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(base, tahoe_ds.genes, k=1000),
        }
        ctrl_base_by_key[tkey] = (ctrl, base, list(tahoe_ds.genes))

    for c_idx in k562_cells:
        k_ctrl = k562_ds.expression_matrix[c_idx]
        k_renorm = renormalize_k562_to_tahoe(
            k_ctrl, k562_ds.genes, tahoe_ds.genes, alignment=alignment
        )
        if not verify_source_ordinal_invariance(
            k_ctrl, k562_ds.genes, k_renorm, tahoe_ds.genes, top_k=1000, alignment=alignment
        ):
            raise RuntimeError(f"K562->Tahoe ordinal invariance failed for cell_idx={c_idx}")
        r_base = compute_mean_shift_baseline(k_renorm, tahoe_ds.genes, mean_deltas["tahoe"])
        rkey = f"tahoe_renorm_{c_idx}"
        cell_templates[rkey] = {
            "source_genes": format_top_genes(k_renorm, tahoe_ds.genes, k=1000),
            "baseline_genes": format_top_genes(r_base, tahoe_ds.genes, k=1000),
        }
        ctrl_base_by_key[rkey] = (k_renorm, r_base, list(tahoe_ds.genes))

        k_base = compute_mean_shift_baseline(k_ctrl, k562_ds.genes, mean_deltas["k562"])
        ckey = f"k562_crispr_{c_idx}"
        cell_templates[ckey] = {
            "source_genes": format_top_genes(k_ctrl, k562_ds.genes, k=1000),
            "baseline_genes": format_top_genes(k_base, k562_ds.genes, k=1000),
        }
        ctrl_base_by_key[ckey] = (k_ctrl, k_base, list(k562_ds.genes))

    s2b_template_parity = False
    if s2b_tpl is not None:
        s2b_ct = s2b_tpl["cell_templates"]
        for tkey, expected_tpl in cell_templates.items():
            if tkey not in s2b_ct or s2b_ct[tkey] != expected_tpl:
                raise AssertionError(
                    f"S2B templates.json mismatch for {tkey!r}; refusing silent drift"
                )
        s2b_template_parity = True

    kg_subset: dict[str, str] = {}
    for row in panel["k562_crispr"]:
        gene = str(row["gene_symbol"]).strip().upper()
        if s2b_tpl is not None and gene in s2b_tpl.get("kg_sentences", {}):
            kg_subset[gene] = str(s2b_tpl["kg_sentences"][gene])
            if kg_subset[gene] != kg_all[gene]:
                raise AssertionError(f"S2B kg_sentences mismatch for {gene!r}")
        else:
            kg_subset[gene] = kg_all[gene]

    templates_subset: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "index_version": INDEX_VERSION,
        "preamble": PREAMBLE,
        "cell_strategy": "head",
        "tahoe_cell_indices": list(tahoe_cells),
        "k562_cell_indices": list(k562_cells),
        "cell_templates": cell_templates,
        "kg_sentences": kg_subset,
        "gene_vocabs": {
            "tahoe": " ".join(tahoe_ds.genes),
            "k562": " ".join(k562_ds.genes),
            "shared_18127": " ".join(alignment.shared_genes),
        },
    }

    pb = PromptBuilder(kg_sentences=kg_subset)
    perturbations: list[dict[str, Any]] = []
    n_verified_prompts = 0

    def _add_pert_entries(
        rows: Sequence[Mapping[str, Any]],
        *,
        stratum: str,
        context_id: str,
        branch: str,
        decoder_name: str,
        modality: str,
        cells: Sequence[int],
    ) -> None:
        nonlocal n_verified_prompts
        for row in rows:
            pid = str(row["perturbation_id"])
            if modality == "small_molecule":
                name = str(row["drug_name"])
                smiles = str(row["smiles_canonical"])
                spec = PerturbationSpec(
                    modality="small_molecule",
                    context_id=context_id,  # type: ignore[arg-type]
                    decoder_name=decoder_name,  # type: ignore[arg-type]
                    drug_name=name,
                    smiles=smiles,
                    concentration_um=concentration_um,
                )
            else:
                name = str(row["gene_symbol"]).strip().upper()
                smiles = None
                spec = PerturbationSpec(
                    modality="crispr_knockdown",
                    context_id=context_id,  # type: ignore[arg-type]
                    decoder_name=decoder_name,  # type: ignore[arg-type]
                    gene_symbol=name,
                )

            repeats: list[list[Any]] = []
            for rep_idx, c_idx in enumerate(cells):
                tkey = f"{branch}_{c_idx}"
                ctrl, base, genes = ctrl_base_by_key[tkey]
                expected_prompt, expected_sha = pb.build_with_hash(spec, genes, ctrl, base)
                probe_task: dict[str, Any] = {
                    "task_id": f"verify|{context_id}|{pid}|r{rep_idx}",
                    "modality": modality,
                    "template_key": tkey,
                    "prompt_sha256": expected_sha,
                    "name": name,
                }
                if modality == "small_molecule":
                    probe_task["drug_name"] = name
                    probe_task["smiles"] = smiles
                    probe_task["concentration_um"] = concentration_um
                else:
                    probe_task["gene_symbol"] = name
                reconstructed = reconstruct_turn_prompt(
                    probe_task, templates_subset, verify_sha256=True
                )
                if reconstructed != expected_prompt:
                    raise AssertionError(f"Prompt parity failed for {pid!r} r{rep_idx}")
                repeats.append([int(rep_idx), int(c_idx), expected_sha])
                n_verified_prompts += 1

            entry: dict[str, Any] = {
                "stratum": stratum,
                "context_id": context_id,
                "branch": branch,
                "decoder_name": decoder_name,
                "modality": modality,
                "perturbation_id": pid,
                "name": name,
                "moa": row.get("moa") if modality == "small_molecule" else None,
                "inclusion_tier": (
                    str(row.get("inclusion_tier") or "core_clinical")
                    if modality == "small_molecule"
                    else "crispr_target"
                ),
                "repeats": repeats,
            }
            if modality == "small_molecule":
                entry["smiles"] = smiles
                entry["concentration_um"] = float(concentration_um)
            perturbations.append(entry)

    _add_pert_entries(
        panel["tahoe_solid"],
        stratum="tahoe_solid",
        context_id="tahoe_solid",
        branch="tahoe_native",
        decoder_name="tahoe",
        modality="small_molecule",
        cells=tahoe_cells,
    )
    _add_pert_entries(
        panel["k562_drugs"],
        stratum="k562_drugs",
        context_id="k562_aligned",
        branch="tahoe_renorm",
        decoder_name="tahoe",
        modality="small_molecule",
        cells=k562_cells,
    )
    _add_pert_entries(
        panel["k562_crispr"],
        stratum="k562_crispr",
        context_id="k562_aligned",
        branch="k562_crispr",
        decoder_name="k562",
        modality="crispr_knockdown",
        cells=k562_cells,
    )

    all_planned_hashes = {
        str(rep[2]) for pert in perturbations for rep in pert["repeats"]
    }
    s2b_length_hints = _load_s2b_length_hints(s2b_shards_dir, all_planned_hashes)

    panel_manifest: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "index_version": INDEX_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "n_perturbations": len(perturbations),
        "n_planned_repeats": int(n_planned_repeats),
        "n_prompts_sha256_verified": int(n_verified_prompts),
        "s2b_template_parity_verified": bool(s2b_template_parity),
        "n_s2b_length_hints": len(s2b_length_hints),
        "s2b_length_hints": s2b_length_hints,
        "stratum_counts": {
            "tahoe_solid": len(panel["tahoe_solid"]),
            "k562_drugs": len(panel["k562_drugs"]),
            "k562_crispr": len(panel["k562_crispr"]),
        },
        "branch_defaults": {
            "tahoe_native": {
                "decoder_name": "tahoe",
                "modality": "small_molecule",
                "concentration_um": float(concentration_um),
            },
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
        "perturbations": perturbations,
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    panel_path = work_dir / "panel_manifest.json"
    tpl_path = work_dir / "templates_subset.json"
    panel_path.write_text(
        json.dumps(panel_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tpl_path.write_text(
        json.dumps(templates_subset, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )

    tpl_bytes = int(tpl_path.stat().st_size)
    panel_bytes = int(panel_path.stat().st_size)
    if tpl_bytes >= 1024 * 1024:
        raise RuntimeError(
            f"templates_subset.json exceeded 1 MiB budget: {tpl_bytes:,} bytes"
        )

    return {
        "panel_manifest_path": panel_path.as_posix(),
        "templates_subset_path": tpl_path.as_posix(),
        "panel_manifest_bytes": panel_bytes,
        "templates_subset_bytes": tpl_bytes,
        "n_perturbations": len(perturbations),
        "stratum_counts": panel_manifest["stratum_counts"],
        "n_prompts_sha256_verified": n_verified_prompts,
        "s2b_template_parity_verified": s2b_template_parity,
        "n_s2b_length_hints": len(s2b_length_hints),
    }


# ---------------------------------------------------------------------------
# Stage 4 (CPU, $0, offline): Full Decontaminated 2026 Gate 5 Analysis
# ---------------------------------------------------------------------------


def _load_jsonl_records(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing run output JSONL: {jsonl_path}")
    records: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(json.loads(stripped))
    return records


def _summarize_scalar_list(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _reconstruct_config_profiles(
    *,
    panel_manifest: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    assets: Mapping[str, Any],
    alignment: Any,
    n_repeats: int,
) -> dict[str, Any]:
    """Reconstruct Stage 1 consensus + Stage 2 ``residual_delta`` & ``predicted_lfc`` on CPU.

    Strictly follows S2B contracts:
    - Stage 1 dedup via ``parse_and_dedup_stage1`` (first-occurrence-wins across both signs).
    - Stage 2 ``NumPyExpressionDecoder`` on NATIVE vocabularies with defensive
      ``np.maximum(0.0, pred_expr)`` before projecting ``k562_aligned`` onto ``shared_18127``.
    - NEVER computes or retains global absolute-expression Pearson.
    """
    from phenocel.index.alignment import renormalize_k562_to_tahoe
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    decoders = assets["decoders"]
    mean_deltas = assets["mean_deltas"]

    tahoe_genes: list[str] = list(tahoe_ds.genes)
    k562_genes: list[str] = list(k562_ds.genes)
    shared_genes: list[str] = list(alignment.shared_genes)
    tahoe_vocab_set = frozenset(g.upper() for g in tahoe_genes)
    k562_vocab_set = frozenset(g.upper() for g in k562_genes)
    shared_vocab_set = frozenset(g.upper() for g in shared_genes)

    # Pre-index shared_18127 projection column indices for both native vocabs.
    tahoe_to_idx = {g.upper(): i for i, g in enumerate(tahoe_genes)}
    k562_to_idx = {g.upper(): i for i, g in enumerate(k562_genes)}
    tahoe_shared_idx = np.asarray([tahoe_to_idx[g.upper()] for g in shared_genes], dtype=np.int64)
    k562_shared_idx = np.asarray([k562_to_idx[g.upper()] for g in shared_genes], dtype=np.int64)

    # Precompute control & baseline vectors per (branch, cell_idx).
    ctrl_base_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def _get_ctrl_base(branch: str, cell_idx: int) -> tuple[np.ndarray, np.ndarray]:
        key = (branch, int(cell_idx))
        if key not in ctrl_base_cache:
            if branch == "tahoe_native":
                ctrl = tahoe_ds.expression_matrix[cell_idx]
                base = compute_mean_shift_baseline(ctrl, tahoe_genes, mean_deltas["tahoe"])
            elif branch == "tahoe_renorm":
                k_ctrl = k562_ds.expression_matrix[cell_idx]
                ctrl = renormalize_k562_to_tahoe(
                    k_ctrl, k562_genes, tahoe_genes, alignment=alignment
                )
                base = compute_mean_shift_baseline(ctrl, tahoe_genes, mean_deltas["tahoe"])
            elif branch == "k562_crispr":
                ctrl = k562_ds.expression_matrix[cell_idx]
                base = compute_mean_shift_baseline(ctrl, k562_genes, mean_deltas["k562"])
            else:
                raise ValueError(f"Unsupported branch {branch!r}")
            ctrl_base_cache[key] = (ctrl, base)
        return ctrl_base_cache[key]

    # Index latest non-error record by (context_id, perturbation_id, repeat_idx).
    rec_by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    n_errors = 0
    total_tokens = 0
    total_syntax_valid = 0
    total_vocab_valid = 0
    total_gen_tokens = 0

    for rec in records:
        if rec.get("error"):
            n_errors += 1
            continue
        k = (str(rec["context_id"]), str(rec["perturbation_id"]), int(rec["repeat_idx"]))
        rec_by_key[k] = rec

    profiles: dict[str, dict[str, Any]] = {}
    for pert in panel_manifest["perturbations"]:
        ctx_id = str(pert["context_id"])
        pid = str(pert["perturbation_id"])
        stratum = str(pert["stratum"])
        branch = str(pert["branch"])
        decoder_name = str(pert["decoder_name"])
        pert_key = f"{ctx_id}|{pid}"

        native_vocab = tahoe_vocab_set if decoder_name == "tahoe" else k562_vocab_set
        native_genes = tahoe_genes if decoder_name == "tahoe" else k562_genes
        decoder = decoders[decoder_name]

        rep_stage1_lists: list[tuple[list[str], list[str]]] = []
        rep_ordered_signed: dict[int, list[str]] = {}
        rep_res_deltas: list[np.ndarray] = []
        rep_lfcs: list[np.ndarray] = []
        rep_shared_res: list[np.ndarray] = []
        rep_shared_lfcs: list[np.ndarray] = []

        for rep_entry in pert["repeats"][:n_repeats]:
            rep_idx, cell_idx, _sha = rep_entry
            r_int = int(rep_idx)
            c_int = int(cell_idx)
            rec = rec_by_key.get((ctx_id, pid, r_int))
            if rec is None:
                continue
            raw_text = str(rec.get("raw_text") or "")
            total_gen_tokens += int(rec.get("generated_token_count", 0))
            up, down, st = parse_and_dedup_stage1(raw_text, native_vocab)
            total_tokens += int(st["n_total_tokens"])
            total_syntax_valid += int(st["n_syntax_valid"])
            total_vocab_valid += int(st["n_vocab_valid"])

            rep_stage1_lists.append((up, down))
            rep_ordered_signed[r_int] = parse_and_dedup_stage1_ordered(raw_text, native_vocab)

            ctrl_expr, baseline = _get_ctrl_base(branch, c_int)
            pred_expr_raw, _ = decoder.reconstruct((up, down), native_genes, ctrl_expr, baseline)
            pred_expr = np.maximum(np.float32(0.0), pred_expr_raw)
            res_native = pred_expr.astype(np.float64) - baseline.astype(np.float64)
            lfc_native = pred_expr.astype(np.float64) - ctrl_expr.astype(np.float64)

            if ctx_id == "tahoe_solid":
                rep_res_deltas.append(res_native)
                rep_lfcs.append(lfc_native)
                rep_shared_res.append(res_native[tahoe_shared_idx])
                rep_shared_lfcs.append(lfc_native[tahoe_shared_idx])
            else:
                proj_idx = tahoe_shared_idx if decoder_name == "tahoe" else k562_shared_idx
                res_shared = res_native[proj_idx]
                lfc_shared = lfc_native[proj_idx]
                rep_res_deltas.append(res_shared)
                rep_lfcs.append(lfc_shared)
                rep_shared_res.append(res_shared)
                rep_shared_lfcs.append(lfc_shared)

        if not rep_stage1_lists:
            raise RuntimeError(
                f"Zero valid completed repeats for {pert_key!r} (expected n_repeats={n_repeats})"
            )

        w_bar_native, pi_native = aggregate_stage1_consensus(rep_stage1_lists)
        if ctx_id == "k562_aligned":
            w_bar_ctx = {g: v for g, v in w_bar_native.items() if g in shared_vocab_set}
        else:
            w_bar_ctx = w_bar_native

        profiles[pert_key] = {
            "pert_key": pert_key,
            "stratum": stratum,
            "context_id": ctx_id,
            "branch": branch,
            "decoder_name": decoder_name,
            "perturbation_id": pid,
            "name": str(pert["name"]),
            "modality": str(pert["modality"]),
            "n_valid_repeats": len(rep_stage1_lists),
            "w_bar": w_bar_ctx,
            "pi_mean": float(np.mean(list(pi_native.values()))) if pi_native else 0.0,
            "rep_ordered_signed": rep_ordered_signed,
            "mean_residual_delta": np.mean(np.stack(rep_res_deltas, axis=0), axis=0),
            "mean_predicted_lfc": np.mean(np.stack(rep_lfcs, axis=0), axis=0),
            "mean_shared_residual_delta": np.mean(np.stack(rep_shared_res, axis=0), axis=0),
            "mean_shared_predicted_lfc": np.mean(np.stack(rep_shared_lfcs, axis=0), axis=0),
        }

    return {
        "profiles": profiles,
        "quality": {
            "n_records_loaded": len(records),
            "n_errors": int(n_errors),
            "n_perturbations_complete": len(profiles),
            "total_generated_tokens": int(total_gen_tokens),
            "total_parsed_tokens": int(total_tokens),
            "syntax_valid_rate": (
                float(total_syntax_valid / total_tokens) if total_tokens > 0 else 0.0
            ),
            "vocab_valid_rate": (
                float(total_vocab_valid / total_tokens) if total_tokens > 0 else 0.0
            ),
        },
    }


def _build_consensus_scoring_query(
    index: Any,
    w_bar: Mapping[str, float],
    mean_lfc: np.ndarray,
    *,
    exclude_row: int | None,
    label: str,
) -> Any:
    """Build a ``QuerySignature`` preserving exact consensus ``w_bar`` and robust Stage 2 Z."""
    from phenocel.scoring.dual_space import robust_zscore
    from phenocel.scoring.types import QuerySignature

    gene_to_col = index.gene_to_col
    s1_pairs = sorted(
        (gene_to_col[g.upper()], float(v))
        for g, v in w_bar.items()
        if g.upper() in gene_to_col and v != 0.0 and math.isfinite(v)
    )
    if s1_pairs:
        s1_cols = np.asarray([c for c, _ in s1_pairs], dtype=np.int64)
        s1_vals = np.asarray([v for _, v in s1_pairs], dtype=np.float64)
    else:
        s1_cols = np.empty(0, dtype=np.int64)
        s1_vals = np.empty(0, dtype=np.float64)

    z_vec = robust_zscore(np.asarray(mean_lfc, dtype=np.float64))
    s2_cols = np.flatnonzero(z_vec != 0.0).astype(np.int64, copy=False)
    s2_vals = z_vec[s2_cols].astype(np.float64, copy=True)

    s1_cols.flags.writeable = False
    s1_vals.flags.writeable = False
    s2_cols.flags.writeable = False
    s2_vals.flags.writeable = False

    return QuerySignature(
        origin="external_lfc",
        stage1_cols=s1_cols,
        stage1_vals=s1_vals,
        stage2_cols=s2_cols,
        stage2_vals=s2_vals,
        exclude_row=exclude_row,
        n_input_genes=len(index.gene_vocab),
        n_matched_genes=len(index.gene_vocab),
        missing_genes=(),
        conflicting_genes=(),
        label=label,
    )


def _evaluate_downstream_scorer_concordance(
    *,
    panel_manifest: Mapping[str, Any],
    profiles_by_config: Mapping[str, Mapping[str, Mapping[str, Any]]],
    indices_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate downstream ``DualSpaceScorer`` concordance + zero-cost S2B vLLM cross-engine check.

    Returns ``(downstream_by_config, cross_engine_bf16_vs_vllm)``.
    """
    from phenocel.index.store import ContextIndex
    from phenocel.scoring.calibration import compute_tau_vectorized
    from phenocel.scoring.dual_space import DualSpaceScorer, select_top_extreme

    tahoe_dir = indices_root / "tahoe_solid"
    k562_dir = indices_root / "k562_aligned"
    if not (tahoe_dir / "manifest.json").is_file() or not (k562_dir / "manifest.json").is_file():
        return None, None

    with (
        ContextIndex.from_dir(tahoe_dir, expected_context_id="tahoe_solid") as tahoe_idx,
        ContextIndex.from_dir(k562_dir, expected_context_id="k562_aligned") as k562_idx,
    ):
        idx_map = {"tahoe_solid": tahoe_idx, "k562_aligned": k562_idx}
        scorer_map = {
            "tahoe_solid": DualSpaceScorer(tahoe_idx),
            "k562_aligned": DualSpaceScorer(k562_idx),
        }

        def _query_outputs(
            ctx_id: str,
            pert_id: str,
            w_bar: Mapping[str, float],
            mean_lfc: np.ndarray,
            *,
            modalities: tuple[str, ...] | None = None,
        ) -> tuple[list[str], np.ndarray]:
            idx = idx_map[ctx_id]
            scorer = scorer_map[ctx_id]
            self_row = idx.row_of(pert_id)
            q = _build_consensus_scoring_query(
                idx, w_bar, mean_lfc, exclude_row=self_row, label=pert_id
            )
            res = scorer.search(
                q,
                direction="mimic",
                rank_metric="stage1_xsum",
                top_n=150,
                top_k=25,
                strict_sign=False,
                modalities=modalities,  # type: ignore[arg-type]
            )
            top25_ids = [c.perturbation_id for c in res.candidates]

            # Full-catalog tau vector (excluding self_row) for global tau concordance.
            pos_c, pos_v, neg_c, neg_v = select_top_extreme(q.stage1_cols, q.stage1_vals, 150)
            raw_xsum, _, _, _, _ = scorer._score_stage1_all(
                pos_c, pos_v, neg_c, neg_v, need_xcos_all=False
            )
            q_rows = idx.null_quantiles("stage1_xsum_n150")
            tau_all = compute_tau_vectorized(raw_xsum, q_rows, idx.quantile_grid)
            mask = np.ones(idx.n_perturbations, dtype=np.bool_)
            if self_row is not None:
                mask[self_row] = False
            if modalities is not None:
                mod_set = set(modalities)
                mask &= np.fromiter(
                    (m in mod_set for m in idx.metadata.modality),
                    dtype=np.bool_,
                    count=idx.n_perturbations,
                )
            return top25_ids, tau_all[mask]

        # Precompute bf16_ref downstream outputs.
        ref_profiles = profiles_by_config["bf16_ref"]
        ref_ds_all: dict[str, tuple[list[str], np.ndarray]] = {}
        ref_ds_crispr_drug: dict[str, tuple[list[str], np.ndarray]] = {}

        for pert in panel_manifest["perturbations"]:
            ctx_id = str(pert["context_id"])
            pid = str(pert["perturbation_id"])
            pkey = f"{ctx_id}|{pid}"
            p_ref = ref_profiles[pkey]
            ref_ds_all[pkey] = _query_outputs(
                ctx_id, pid, p_ref["w_bar"], p_ref["mean_predicted_lfc"]
            )
            if str(pert["stratum"]) == "k562_crispr":
                ref_ds_crispr_drug[pkey] = _query_outputs(
                    ctx_id,
                    pid,
                    p_ref["w_bar"],
                    p_ref["mean_predicted_lfc"],
                    modalities=("small_molecule",),
                )

        downstream_by_config: dict[str, Any] = {}
        for cfg_name in ("bf16_ceiling", "int8", "nf4"):
            if cfg_name not in profiles_by_config:
                continue
            cfg_profiles = profiles_by_config[cfg_name]
            jacc25_all: list[float] = []
            rbo25_all: list[float] = []
            top10_overlap_all: list[float] = []
            tau_pearson_all: list[float] = []
            tau_spearman_all: list[float] = []
            by_stratum_j25: dict[str, list[float]] = {}
            by_stratum_tau_sp: dict[str, list[float]] = {}

            crispr_modea_j25: list[float] = []
            crispr_modea_tau_sp: list[float] = []

            for pert in panel_manifest["perturbations"]:
                ctx_id = str(pert["context_id"])
                pid = str(pert["perturbation_id"])
                stratum = str(pert["stratum"])
                pkey = f"{ctx_id}|{pid}"
                p_cfg = cfg_profiles[pkey]

                top25_q, tau_q = _query_outputs(
                    ctx_id, pid, p_cfg["w_bar"], p_cfg["mean_predicted_lfc"]
                )
                top25_r, tau_r = ref_ds_all[pkey]

                j25 = signed_jaccard(top25_q, top25_r, top_k=25)
                rbo25 = rank_biased_overlap(top25_q, top25_r, p=0.9, depth=25)
                denom10 = float(max(1, min(10, len(top25_r))))
                ov10 = len(set(top25_q[:10]) & set(top25_r[:10])) / denom10
                t_p = _safe_pearson(tau_q, tau_r)
                t_s = _safe_spearman(tau_q, tau_r)

                jacc25_all.append(j25)
                rbo25_all.append(rbo25)
                top10_overlap_all.append(ov10)
                tau_pearson_all.append(t_p)
                tau_spearman_all.append(t_s)
                by_stratum_j25.setdefault(stratum, []).append(j25)
                by_stratum_tau_sp.setdefault(stratum, []).append(t_s)

                if stratum == "k562_crispr":
                    m_top25_q, m_tau_q = _query_outputs(
                        ctx_id,
                        pid,
                        p_cfg["w_bar"],
                        p_cfg["mean_predicted_lfc"],
                        modalities=("small_molecule",),
                    )
                    m_top25_r, m_tau_r = ref_ds_crispr_drug[pkey]
                    crispr_modea_j25.append(signed_jaccard(m_top25_q, m_top25_r, top_k=25))
                    crispr_modea_tau_sp.append(_safe_spearman(m_tau_q, m_tau_r))

            downstream_by_config[cfg_name] = {
                "top25_jaccard_mean": float(np.mean(jacc25_all)),
                "top25_rbo_09_mean": float(np.mean(rbo25_all)),
                "top10_overlap_mean": float(np.mean(top10_overlap_all)),
                "tau_pearson_mean": float(np.mean(tau_pearson_all)),
                "tau_spearman_mean": float(np.mean(tau_spearman_all)),
                "per_stratum": {
                    s: {
                        "top25_jaccard_mean": float(np.mean(by_stratum_j25[s])),
                        "tau_spearman_mean": float(np.mean(by_stratum_tau_sp[s])),
                    }
                    for s in sorted(by_stratum_j25.keys())
                },
                "k562_crispr_mode_a_drugs_only": {
                    "n_queries": len(crispr_modea_j25),
                    "top25_jaccard_mean": (
                        float(np.mean(crispr_modea_j25)) if crispr_modea_j25 else 0.0
                    ),
                    "tau_spearman_mean": (
                        float(np.mean(crispr_modea_tau_sp)) if crispr_modea_tau_sp else 0.0
                    ),
                },
            }

        # Zero-GPU-cost cross-engine diagnostic: bf16_ref (transformers) vs S2B vLLM index.
        ce_j50: list[float] = []
        ce_rbo50: list[float] = []
        ce_w_p: list[float] = []
        ce_w_s: list[float] = []
        ce_lfc_p: list[float] = []
        ce_lfc_s: list[float] = []
        ce_ds_j25: list[float] = []
        ce_ds_tau_s: list[float] = []
        ce_q_lfc_by_stratum: dict[str, list[np.ndarray]] = {}
        ce_vllm_lfc_by_stratum: dict[str, list[np.ndarray]] = {}

        for pert in panel_manifest["perturbations"]:
            ctx_id = str(pert["context_id"])
            pid = str(pert["perturbation_id"])
            stratum = str(pert["stratum"])
            pkey = f"{ctx_id}|{pid}"
            idx = idx_map[ctx_id]
            row_i = idx.row_of(pid)
            if row_i is None:
                continue

            cols, vals = idx.stage1_row(row_i)
            vllm_w_bar = {idx.gene_vocab[int(c)]: float(v) for c, v in zip(cols, vals, strict=True)}
            vllm_lfc = np.asarray(idx.stage2_lfc[row_i], dtype=np.float64)

            p_ref = ref_profiles[pkey]
            ref_w_bar = p_ref["w_bar"]
            ref_lfc = np.asarray(p_ref["mean_predicted_lfc"], dtype=np.float64)

            tok_ref = consensus_to_ranked_signed_tokens(ref_w_bar)
            tok_vllm = consensus_to_ranked_signed_tokens(vllm_w_bar)
            ce_j50.append(signed_jaccard(tok_ref, tok_vllm, top_k=50))
            ce_rbo50.append(rank_biased_overlap(tok_ref, tok_vllm, p=0.9, depth=50))

            union_g = sorted(set(ref_w_bar.keys()) | set(vllm_w_bar.keys()))
            if len(union_g) >= 2:
                va = np.array([ref_w_bar.get(g, 0.0) for g in union_g], dtype=np.float64)
                vb = np.array([vllm_w_bar.get(g, 0.0) for g in union_g], dtype=np.float64)
                ce_w_p.append(_safe_pearson(va, vb))
                ce_w_s.append(_safe_spearman(va, vb))

            ce_lfc_p.append(_safe_pearson(ref_lfc, vllm_lfc))
            ce_lfc_s.append(_safe_spearman(ref_lfc, vllm_lfc))
            ce_q_lfc_by_stratum.setdefault(stratum, []).append(ref_lfc)
            ce_vllm_lfc_by_stratum.setdefault(stratum, []).append(vllm_lfc)

            vllm_top25, vllm_tau = _query_outputs(ctx_id, pid, vllm_w_bar, vllm_lfc)
            ref_top25, ref_tau = ref_ds_all[pkey]
            ce_ds_j25.append(signed_jaccard(ref_top25, vllm_top25, top_k=25))
            ce_ds_tau_s.append(_safe_spearman(ref_tau, vllm_tau))

        ce_pds_centered = compute_stratified_pds(
            {s: np.stack(v, axis=0) for s, v in ce_q_lfc_by_stratum.items()},
            {s: np.stack(v, axis=0) for s, v in ce_vllm_lfc_by_stratum.items()},
            center_stratum_mean=True,
        )
        cross_engine = {
            "n_perturbations_matched": len(ce_j50),
            "note": (
                "Zero-GPU-cost cross-engine diagnostic comparing Gate 5 bf16_ref "
                "(transformers==5.25.0) against S2B v0.1 index vectors (vllm==0.34.0, "
                "n_repeats=5). Differences include both engine variance and repeat-count variance."
            ),
            "stage1_top50_signed_jaccard_mean": float(np.mean(ce_j50)) if ce_j50 else 0.0,
            "stage1_top50_rbo_09_norm_mean": float(np.mean(ce_rbo50)) if ce_rbo50 else 0.0,
            "stage1_w_bar_pearson_mean": float(np.mean(ce_w_p)) if ce_w_p else 0.0,
            "stage1_w_bar_spearman_mean": float(np.mean(ce_w_s)) if ce_w_s else 0.0,
            "stage2_predicted_lfc_pearson_full_mean": float(np.mean(ce_lfc_p)) if ce_lfc_p else 0.0,
            "stage2_predicted_lfc_spearman_full_mean": (
                float(np.mean(ce_lfc_s)) if ce_lfc_s else 0.0
            ),
            "stratum_centered_lfc_pds": ce_pds_centered,
            "downstream_top25_jaccard_mean": float(np.mean(ce_ds_j25)) if ce_ds_j25 else 0.0,
            "downstream_tau_spearman_mean": float(np.mean(ce_ds_tau_s)) if ce_ds_tau_s else 0.0,
        }
        return downstream_by_config, cross_engine


def run_gate5_analysis(
    *,
    input_dir: Path = DEFAULT_WORK_DIR,
    output_path: Path = DEFAULT_BENCHMARK_OUTPUT,
    indices_root: Path = DEFAULT_INDICES_ROOT,
    artifacts_dir: Path | None = None,
    n_repeats: int | None = None,
) -> dict[str, Any]:
    """Execute complete offline CPU Gate 5 quantization analysis (ZERO absolute-expr Pearson)."""
    from phenocel.index.alignment import build_gene_alignment_map

    panel_manifest = json.loads(
        (input_dir / "panel_manifest.json").read_text(encoding="utf-8")
    )
    smoke_path = input_dir / "smoke_results.json"
    smoke_summary = (
        json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else None
    )
    run_sum_path = input_dir / "run_summary.json"
    run_summary = (
        json.loads(run_sum_path.read_text(encoding="utf-8")) if run_sum_path.is_file() else None
    )

    runs_dir = input_dir / "runs"
    raw_records_by_cfg: dict[str, list[dict[str, Any]]] = {}
    for cfg_name in RUN_CONFIG_NAMES:
        raw_records_by_cfg[cfg_name] = _load_jsonl_records(runs_dir / f"{cfg_name}.jsonl")

    # Infer n_repeats from run_summary or completed bf16_ref records when not explicit.
    if n_repeats is None:
        if run_summary and run_summary.get("n_repeats"):
            eff_n_repeats = int(run_summary["n_repeats"])
        else:
            ref_reps = {
                int(r["repeat_idx"]) for r in raw_records_by_cfg["bf16_ref"] if not r.get("error")
            }
            eff_n_repeats = max(ref_reps) + 1 if ref_reps else 1
    else:
        eff_n_repeats = int(n_repeats)

    assets = load_cellgemma_assets(artifacts_dir=artifacts_dir)
    tahoe_ds = assets["tahoe_controls"]
    k562_ds = assets["k562_controls"]
    alignment = build_gene_alignment_map(k562_ds.genes, tahoe_ds.genes)
    vocab_by_stratum = {
        "tahoe_solid": list(tahoe_ds.genes),
        "k562_drugs": list(alignment.shared_genes),
        "k562_crispr": list(alignment.shared_genes),
    }

    reconstructed: dict[str, dict[str, Any]] = {}
    for cfg_name in RUN_CONFIG_NAMES:
        reconstructed[cfg_name] = _reconstruct_config_profiles(
            panel_manifest=panel_manifest,
            records=raw_records_by_cfg[cfg_name],
            assets=assets,
            alignment=alignment,
            n_repeats=eff_n_repeats,
        )

    profiles_by_config = {cfg: reconstructed[cfg]["profiles"] for cfg in RUN_CONFIG_NAMES}
    ref_profiles = profiles_by_config["bf16_ref"]

    # Group ordered perturbation keys by stratum for reproducible matrix alignment.
    keys_by_stratum: dict[str, list[str]] = {}
    all_keys_ordered: list[str] = []
    for pert in panel_manifest["perturbations"]:
        pkey = f"{pert['context_id']}|{pert['perturbation_id']}"
        stratum = str(pert["stratum"])
        keys_by_stratum.setdefault(stratum, []).append(pkey)
        all_keys_ordered.append(pkey)

    def _stack_by_stratum(
        profs: Mapping[str, Mapping[str, Any]], field: str
    ) -> dict[str, np.ndarray]:
        return {
            s: np.stack([profs[k][field] for k in keys], axis=0)
            for s, keys in keys_by_stratum.items()
        }

    ref_res_by_stratum = _stack_by_stratum(ref_profiles, "mean_residual_delta")
    ref_lfc_by_stratum = _stack_by_stratum(ref_profiles, "mean_predicted_lfc")
    ref_shared_lfc_pooled = np.stack(
        [ref_profiles[k]["mean_shared_predicted_lfc"] for k in all_keys_ordered], axis=0
    )

    # Analytical & empirical verification that a collapsed zero-residual model scores:
    # - 0.500 EXACTLY on primary intra-stratum residual_delta PDS (L1 & cosine)
    # - 0.500 EXACTLY on stratum-centered predicted_lfc PDS (L1 & cosine)
    # - ~0.816 (biased!) on uncentered pooled shared_18127 predicted_lfc PDS
    zero_res_by_stratum = {s: np.zeros_like(mat) for s, mat in ref_res_by_stratum.items()}
    collapsed_primary_check = compute_stratified_pds(
        zero_res_by_stratum, ref_res_by_stratum, center_stratum_mean=False
    )
    # Collapsed LFC equals baseline - ctrl (identical to predicted_lfc - residual_delta).
    collapsed_lfc_by_stratum = {
        s: ref_lfc_by_stratum[s] - ref_res_by_stratum[s] for s in ref_lfc_by_stratum
    }
    collapsed_centered_lfc_check = compute_stratified_pds(
        collapsed_lfc_by_stratum, ref_lfc_by_stratum, center_stratum_mean=True
    )
    collapsed_pooled_shared_lfc = np.stack(
        [
            ref_profiles[k]["mean_shared_predicted_lfc"]
            - ref_profiles[k]["mean_shared_residual_delta"]
            for k in all_keys_ordered
        ],
        axis=0,
    )
    collapsed_pooled_l1 = compute_pds_matrix(
        collapsed_pooled_shared_lfc, ref_shared_lfc_pooled, metric="l1"
    )
    collapsed_pooled_cos = compute_pds_matrix(
        collapsed_pooled_shared_lfc, ref_shared_lfc_pooled, metric="cosine"
    )

    # Evaluate downstream DualSpaceScorer concordance & zero-cost S2B cross-engine diagnostic.
    downstream_by_config, cross_engine = _evaluate_downstream_scorer_concordance(
        panel_manifest=panel_manifest,
        profiles_by_config=profiles_by_config,
        indices_root=indices_root,
    )

    metrics_by_config: dict[str, dict[str, Any]] = {}
    for cfg_name in ("bf16_ceiling", "int8", "nf4"):
        profs = profiles_by_config[cfg_name]
        q_res_by_stratum = _stack_by_stratum(profs, "mean_residual_delta")
        q_lfc_by_stratum = _stack_by_stratum(profs, "mean_predicted_lfc")
        q_shared_lfc_pooled = np.stack(
            [profs[k]["mean_shared_predicted_lfc"] for k in all_keys_ordered], axis=0
        )

        primary_pds = compute_stratified_pds(
            q_res_by_stratum, ref_res_by_stratum, center_stratum_mean=False
        )
        centered_lfc_pds = compute_stratified_pds(
            q_lfc_by_stratum, ref_lfc_by_stratum, center_stratum_mean=True
        )
        pooled_lfc_l1 = compute_pds_matrix(
            q_shared_lfc_pooled, ref_shared_lfc_pooled, metric="l1"
        )
        pooled_lfc_cos = compute_pds_matrix(
            q_shared_lfc_pooled, ref_shared_lfc_pooled, metric="cosine"
        )

        # Per-perturbation Stage 1 ordinal, DES, delta-Pearson, and delta-Spearman metrics.
        per_pert_metrics: list[dict[str, Any]] = []
        per_repeat_j50: list[float] = []
        per_repeat_rbo50_norm: list[float] = []
        per_repeat_rbo50_raw: list[float] = []

        for pkey in all_keys_ordered:
            p_q = profs[pkey]
            p_r = ref_profiles[pkey]
            stratum = str(p_r["stratum"])
            m_dict = compute_perturbation_delta_and_des_metrics(
                q_residual_delta=p_q["mean_residual_delta"],
                ref_residual_delta=p_r["mean_residual_delta"],
                q_lfc=p_q["mean_predicted_lfc"],
                ref_lfc=p_r["mean_predicted_lfc"],
                q_w_bar=p_q["w_bar"],
                ref_w_bar=p_r["w_bar"],
                gene_vocab=vocab_by_stratum[stratum],
            )
            per_pert_metrics.append({"pert_key": pkey, "stratum": stratum, **m_dict})

            for r_idx in range(eff_n_repeats):
                q_rep_tok = p_q["rep_ordered_signed"].get(r_idx)
                r_rep_tok = p_r["rep_ordered_signed"].get(r_idx)
                if q_rep_tok is not None and r_rep_tok is not None:
                    per_repeat_j50.append(signed_jaccard(q_rep_tok, r_rep_tok, top_k=50))
                    rn, rr = rank_biased_overlap_both(q_rep_tok, r_rep_tok, p=0.9, depth=50)
                    per_repeat_rbo50_norm.append(rn)
                    per_repeat_rbo50_raw.append(rr)

        def _agg(
            metric_keys: Sequence[str],
            _items: Sequence[Mapping[str, Any]] = per_pert_metrics,
        ) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for mk in metric_keys:
                vals = [float(item[mk]) for item in _items]
                s_stats = _summarize_scalar_list(vals)
                out[f"{mk}_mean"] = s_stats["mean"]
                out[f"{mk}_median"] = s_stats["median"]
                out[f"{mk}_std"] = s_stats["std"]
            by_stratum: dict[str, dict[str, float]] = {}
            for s in sorted(keys_by_stratum.keys()):
                s_items = [item for item in _items if item["stratum"] == s]
                by_stratum[s] = {
                    f"{mk}_mean": float(np.mean([float(it[mk]) for it in s_items]))
                    for mk in metric_keys
                }
            out["per_stratum"] = by_stratum
            return out

        stage1_keys = (
            "top50_signed_jaccard",
            "top50_rbo_09_norm",
            "top50_rbo_09_raw",
            "top150_signed_jaccard",
            "w_bar_pearson",
            "w_bar_spearman",
        )
        delta_des_keys = (
            "des_stage1_directional_recovery",
            "des_stage1_signed_deg_jaccard",
            "des_top150_directional_recovery",
            "des_top150_signed_deg_jaccard",
            "des_residual_delta_directional_recovery",
            "des_predicted_lfc_directional_recovery",
            "residual_delta_pearson_full",
            "residual_delta_spearman_full",
            "residual_delta_pearson_emitted_degs",
            "residual_delta_spearman_emitted_degs",
            "residual_delta_pearson_top150",
            "residual_delta_spearman_top150",
            "predicted_lfc_pearson_full",
            "predicted_lfc_spearman_full",
            "predicted_lfc_pearson_emitted_degs",
            "predicted_lfc_spearman_emitted_degs",
            "predicted_lfc_pearson_top150",
            "predicted_lfc_spearman_top150",
        )

        stage1_agg = _agg(stage1_keys)
        stage1_agg["per_repeat_diagnostic"] = {
            "n_repeat_pairs": len(per_repeat_j50),
            "per_repeat_top50_signed_jaccard_mean": (
                float(np.mean(per_repeat_j50)) if per_repeat_j50 else 0.0
            ),
            "per_repeat_top50_rbo_09_norm_mean": (
                float(np.mean(per_repeat_rbo50_norm)) if per_repeat_rbo50_norm else 0.0
            ),
            "per_repeat_top50_rbo_09_raw_mean": (
                float(np.mean(per_repeat_rbo50_raw)) if per_repeat_rbo50_raw else 0.0
            ),
        }

        metrics_by_config[cfg_name] = {
            "generation_quality": reconstructed[cfg_name]["quality"],
            "primary_pds_residual_delta": primary_pds,
            "secondary_pds_stratum_centered_lfc": centered_lfc_pds,
            "secondary_diagnostic_pooled_lfc_with_mean_delta_bias": {
                "warning": (
                    "BIASED DIAGNOSTIC ONLY (NOT A GATE 5 METRIC): pooling uncentered "
                    "predicted_lfc = (baseline - ctrl) + residual_delta across the 3 strata "
                    "on shared_18127 leaks stratum-specific mean_delta_global shifts (b - c), "
                    f"giving a collapsed zero-residual model PDS_L1="
                    f"{collapsed_pooled_l1['mean_pds']:.4f} / PDS_cos="
                    f"{collapsed_pooled_cos['mean_pds']:.4f} instead of 0.500 chance."
                ),
                "pooled_lfc_pds_l1": float(pooled_lfc_l1["mean_pds"]),
                "pooled_lfc_pds_cosine": float(pooled_lfc_cos["mean_pds"]),
                "collapsed_zero_residual_model_pds_l1": float(collapsed_pooled_l1["mean_pds"]),
                "collapsed_zero_residual_model_pds_cosine": float(
                    collapsed_pooled_cos["mean_pds"]
                ),
            },
            "stage1_ordinal": stage1_agg,
            "delta_and_des": _agg(delta_des_keys),
            "downstream_dual_space_scorer": (
                downstream_by_config.get(cfg_name) if downstream_by_config else None
            ),
        }

    decision = evaluate_gate5_decision(metrics_by_config, smoke_summary=smoke_summary)

    report: dict[str, Any] = {
        "provenance": {
            "benchmark": "PhenoCel Gate 5 Quantization Benchmark (bf16 vs int8 vs nf4)",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "index_version": INDEX_VERSION,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "n_perturbations": int(panel_manifest["n_perturbations"]),
            "stratum_counts": panel_manifest["stratum_counts"],
            "n_repeats": int(eff_n_repeats),
            "concentration_um": CONCENTRATION_UM,
            "max_new_tokens": MAX_NEW_TOKENS,
            "sampling_params": {
                "do_sample": True,
                "temperature": SAMPLING_TEMPERATURE,
                "top_p": SAMPLING_TOP_P,
                "top_k": SAMPLING_TOP_K,
                "independent_seeds_per_config": True,
            },
            "bnb_skip_modules": list(BNB_SKIP_MODULES),
            "metric_contract_note": (
                "Global absolute-expression Pearson is strictly prohibited and omitted. "
                "Primary PDS is computed intra-stratum on Stage 2 residual_delta "
                "(collapsed-model chance = 0.500 exact)."
            ),
        },
        "collapsed_zero_residual_chance_verification": {
            "primary_intra_stratum_residual_delta_pds_l1": float(
                collapsed_primary_check["weighted_mean_pds_l1"]
            ),
            "primary_intra_stratum_residual_delta_pds_cosine": float(
                collapsed_primary_check["weighted_mean_pds_cosine"]
            ),
            "stratum_centered_lfc_pds_l1": float(
                collapsed_centered_lfc_check["weighted_mean_pds_l1"]
            ),
            "stratum_centered_lfc_pds_cosine": float(
                collapsed_centered_lfc_check["weighted_mean_pds_cosine"]
            ),
            "uncentered_pooled_shared_lfc_pds_l1_biased": float(collapsed_pooled_l1["mean_pds"]),
            "uncentered_pooled_shared_lfc_pds_cosine_biased": float(
                collapsed_pooled_cos["mean_pds"]
            ),
        },
        "bf16_ref_quality": reconstructed["bf16_ref"]["quality"],
        "smoke_hardware_and_audit_summary": (
            {
                "smoke_estimated_gpu_seconds": smoke_summary.get("smoke_estimated_gpu_seconds"),
                "smoke_estimated_gross_usd": smoke_summary.get("smoke_estimated_gross_usd"),
                "configs": {
                    k: {
                        "status": v.get("status"),
                        "gpu_name": v.get("gpu_name"),
                        "package_versions": v.get("package_versions"),
                        "model_load_time_s": v.get("model_load_time_s"),
                        "vram_model_allocated_gb": v.get("vram_model_allocated_gb"),
                        "vram_peak_allocated_gb": v.get("vram_peak_allocated_gb"),
                        "vram_peak_reserved_gb": v.get("vram_peak_reserved_gb"),
                        "audit_passed": (v.get("audit") or {}).get("passed"),
                        "all_params_on_cuda0": (v.get("audit") or {}).get("all_params_on_cuda0"),
                        "n_params_checked": (v.get("audit") or {}).get("n_params_checked"),
                        "param_devices": (v.get("audit") or {}).get("param_devices"),
                        "audit_counts": (v.get("audit") or {}).get("counts"),
                        "throughput_probe": v.get("throughput_probe"),
                    }
                    for k, v in (smoke_summary.get("configs") or {}).items()
                },
                "greedy_comparison_vs_bf16": smoke_summary.get("greedy_comparison_vs_bf16"),
            }
            if smoke_summary
            else None
        ),
        "run_telemetry": run_summary,
        "configs_vs_bf16_ref": metrics_by_config,
        "cross_engine_diagnostic_bf16_transformers_vs_s2b_vllm": cross_engine,
        "gate5_decision": decision,
    }

    sanitized = sanitize_json_payload(report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(sanitized, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return dict(sanitized)


# ---------------------------------------------------------------------------
# Modal GPU Workers & Coordinator (strictly guarded for Zero-Modal hosts)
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
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }

    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    staging_vol = modal.Volume.from_name(STAGING_VOLUME_NAME, create_if_missing=True)

    # Top-level coordinator App: zero heavy GPU image attached.
    app = modal.App("phenocel-s3b-quant")
    # Isolated GPU worker App pinned to transformers==5.25.0 + bitsandbytes==0.50.2.
    quant_app = modal.App("phenocel-s3b-quant-worker")

    quant_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.15.0",
            "transformers==5.25.0",
            "accelerate==1.16.0",
            "bitsandbytes==0.50.2",
            "safetensors==0.8.0",
            "huggingface-hub==2.5.0",
            "numpy",
        )
        .env(_HF_CONTAINER_ENV)
    )

    @quant_app.cls(
        image=quant_image,
        gpu=DEFAULT_GPU,
        timeout=5400,
        startup_timeout=900,
        scaledown_window=60,
        retries=modal.Retries(max_retries=0),
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    class QuantBenchWorker:
        """Warm-container ``transformers`` + ``bitsandbytes`` worker for Gate 5.

        NOTE: ``modal==1.7.0`` ``modal.parameter()`` ONLY supports
        ``int, str, bytes, bool`` (no ``float``, no ``from __future__ import annotations``).
        """

        quant_mode: str = modal.parameter(default="bf16")

        @modal.enter()
        def load_model(self) -> None:
            import logging

            import accelerate
            import bitsandbytes as bnb
            import safetensors
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            # Silence per-matmul MatMul8bitLt bfloat16->float16 cast warning spam
            # (258 warnings/step * 4096 steps would flood Modal stderr & throttle int8).
            logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
            logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

            if self.quant_mode not in QUANT_MODES:
                raise ValueError(f"Unsupported quant_mode={self.quant_mode!r}")

            model_dir = Path(MODEL_LOCAL_DIR)
            if not (model_dir / "config.json").exists():
                raise RuntimeError(
                    f"Model weights not found at {MODEL_LOCAL_DIR}. "
                    "Run `scripts/smoke_test_modal.py --stage cache` first."
                )

            self.gpu_name = (
                str(torch.cuda.get_device_name(0))
                if torch.cuda.is_available()
                else _query_gpu_name_no_cuda_init()
            )
            self.package_versions = {
                "torch": str(torch.__version__),
                "transformers": str(transformers.__version__),
                "accelerate": str(accelerate.__version__),
                "bitsandbytes": str(bnb.__version__),
                "safetensors": str(safetensors.__version__),
            }

            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), local_files_only=True
            )
            self.tokenizer.padding_side = "left"

            load_kwargs: dict[str, Any] = {
                "dtype": torch.bfloat16,
                "attn_implementation": "sdpa",
                "device_map": {"": 0},
                "local_files_only": True,
            }
            if self.quant_mode == "int8":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0,
                    llm_int8_skip_modules=list(BNB_SKIP_MODULES),
                )
            elif self.quant_mode == "nf4":
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    llm_int8_skip_modules=list(BNB_SKIP_MODULES),
                )

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            self.model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
            self.model.eval()
            torch.cuda.synchronize()
            self.model_load_time_s = float(time.perf_counter() - t0)

            self.vram_model_allocated_gb = float(torch.cuda.memory_allocated(0) / (1024.0**3))
            self.vram_model_reserved_gb = float(torch.cuda.memory_reserved(0) / (1024.0**3))
            self.vram_load_peak_allocated_gb = float(
                torch.cuda.max_memory_allocated(0) / (1024.0**3)
            )

            # Fail fast immediately if ANY PLE / embedding / lm_head / CUDA invariant is broken!
            self.audit = audit_quantized_model(
                self.model,
                self.quant_mode,
                require_cuda=True,
            )

        def _generate_batch_once(
            self,
            mb_tasks: Sequence[Mapping[str, Any]],
            mb_ids: Sequence[Sequence[int]],
            *,
            pad_token_id: int,
            bos_token_id: int | None,
            stop_token_ids: list[int],
            max_new_tokens: int,
            do_sample: bool,
            batch_seed: int | None,
            min_new_tokens: int | None = None,
            include_token_ids: bool = False,
        ) -> tuple[list[dict[str, Any]], float, int]:
            import torch
            from transformers import GenerationConfig

            padded_ids, attn_mask = build_left_padded_batch(mb_ids, pad_token_id)
            prompt_padded_len = len(padded_ids[0])
            input_ids_t = torch.tensor(padded_ids, dtype=torch.long, device="cuda:0")
            attention_mask_t = torch.tensor(attn_mask, dtype=torch.long, device="cuda:0")

            gen_kwargs: dict[str, Any] = {
                "do_sample": bool(do_sample),
                "max_new_tokens": int(max_new_tokens),
                "pad_token_id": int(pad_token_id),
                "eos_token_id": list(stop_token_ids),
                "use_cache": True,
            }
            if bos_token_id is not None:
                gen_kwargs["bos_token_id"] = int(bos_token_id)
            if min_new_tokens is not None:
                gen_kwargs["min_new_tokens"] = int(min_new_tokens)
            if do_sample:
                gen_kwargs["temperature"] = SAMPLING_TEMPERATURE
                gen_kwargs["top_p"] = SAMPLING_TOP_P
                gen_kwargs["top_k"] = SAMPLING_TOP_K
            gen_cfg = GenerationConfig(**gen_kwargs)

            if batch_seed is not None:
                torch.manual_seed(int(batch_seed))
                torch.cuda.manual_seed_all(int(batch_seed))

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = self.model.generate(
                    input_ids=input_ids_t,
                    attention_mask=attention_mask_t,
                    generation_config=gen_cfg,
                )
            torch.cuda.synchronize()
            elapsed = float(time.perf_counter() - t0)

            stop_set = set(stop_token_ids)
            per_item_lat = elapsed / float(max(1, len(mb_tasks)))
            records: list[dict[str, Any]] = []
            for idx, (task, orig_ids) in enumerate(zip(mb_tasks, mb_ids, strict=True)):
                gen_slice = out_ids[idx, prompt_padded_len:].tolist()
                decode_ids, gen_count, finish_reason = trim_generated_token_ids(
                    gen_slice,
                    stop_token_ids=stop_set,
                    pad_token_id=pad_token_id,
                    max_new_tokens=int(max_new_tokens),
                )
                raw_text = self.tokenizer.decode(decode_ids, skip_special_tokens=True).strip()
                rec: dict[str, Any] = {
                    "task_id": task["task_id"],
                    "config_name": task["config_name"],
                    "quant_mode": self.quant_mode,
                    "stratum": task["stratum"],
                    "context_id": task["context_id"],
                    "branch": task["branch"],
                    "decoder_name": task["decoder_name"],
                    "perturbation_id": task["perturbation_id"],
                    "name": task["name"],
                    "modality": task["modality"],
                    "repeat_idx": int(task["repeat_idx"]),
                    "cell_idx": int(task["cell_idx"]),
                    "task_seed": int(task["seed"]),
                    "batch_seed": int(batch_seed) if batch_seed is not None else None,
                    "prompt_sha256": task["prompt_sha256"],
                    "prompt_token_count": len(orig_ids),
                    "prompt_padded_len": int(prompt_padded_len),
                    "batch_size": len(mb_tasks),
                    "generated_token_count": int(gen_count),
                    "finish_reason": finish_reason,
                    "raw_text": raw_text,
                    "latency_sec": float(per_item_lat),
                    "gpu_name": self.gpu_name,
                    "error": None,
                }
                if include_token_ids:
                    rec["token_ids"] = [int(x) for x in decode_ids]
                records.append(rec)

            del input_ids_t, attention_mask_t, out_ids
            return records, elapsed, int(prompt_padded_len)

        @modal.method()
        def run_smoke_probe(self) -> dict[str, Any]:
            """Run audit summary + 3-prompt greedy + 3-prompt sampling + 32-step KV probe."""
            import torch

            t_smoke0 = time.perf_counter()
            staging_vol.reload()
            m_dir = Path(STAGING_MOUNT_PATH) / STAGING_S3B_PREFIX / "manifests"
            panel_manifest = json.loads((m_dir / "panel_manifest.json").read_text("utf-8"))
            templates = json.loads((m_dir / "templates_subset.json").read_text("utf-8"))
            vocabs = get_template_gene_vocabs(templates)
            vocab_by_dec = {
                "tahoe": frozenset(vocabs["tahoe"]),
                "k562": frozenset(vocabs["k562"]),
            }

            # 1. Greedy 128-token head/PLE fidelity probe on 3 real prompts.
            greedy_tasks = select_smoke_probe_tasks(
                panel_manifest,
                config_name=f"smoke_greedy_{self.quant_mode}",
                max_new_tokens=SMOKE_GREEDY_MAX_NEW_TOKENS,
            )
            greedy_ids, tok_info = _pretokenize_tasks(
                greedy_tasks,
                templates,
                self.tokenizer,
                max_new_tokens=SMOKE_GREEDY_MAX_NEW_TOKENS,
            )
            pad_id = int(tok_info["pad_token_id"])
            bos_id = tok_info["bos_token_id"]
            stop_ids = list(tok_info["stop_token_ids"])

            greedy_records, greedy_elapsed, _ = self._generate_batch_once(
                greedy_tasks,
                greedy_ids,
                pad_token_id=pad_id,
                bos_token_id=bos_id,
                stop_token_ids=stop_ids,
                max_new_tokens=SMOKE_GREEDY_MAX_NEW_TOKENS,
                do_sample=False,
                batch_seed=None,
                include_token_ids=True,
            )
            for rec in greedy_records:
                rec["validity"] = evaluate_stage1_token_validity(
                    rec["raw_text"], vocab_by_dec[str(rec["decoder_name"])]
                )

            # 2. Official sampling 256-token validity probe on the same 3 real prompts.
            sample_tasks = select_smoke_probe_tasks(
                panel_manifest,
                config_name=f"smoke_sample_{self.quant_mode}",
                max_new_tokens=SMOKE_SAMPLING_MAX_NEW_TOKENS,
            )
            sample_ids, _ = _pretokenize_tasks(
                sample_tasks,
                templates,
                self.tokenizer,
                max_new_tokens=SMOKE_SAMPLING_MAX_NEW_TOKENS,
            )
            sample_seed = compute_config_batch_seed(
                f"smoke_sample_{self.quant_mode}", 0, str(sample_tasks[0]["prompt_sha256"])
            )
            sample_records, sample_elapsed, _ = self._generate_batch_once(
                sample_tasks,
                sample_ids,
                pad_token_id=pad_id,
                bos_token_id=bos_id,
                stop_token_ids=stop_ids,
                max_new_tokens=SMOKE_SAMPLING_MAX_NEW_TOKENS,
                do_sample=True,
                batch_seed=sample_seed,
                include_token_ids=False,
            )
            for rec in sample_records:
                rec["validity"] = evaluate_stage1_token_validity(
                    rec["raw_text"], vocab_by_dec[str(rec["decoder_name"])]
                )

            # 3. Realistic-KV 32-step timed decode probe on all 50 panel prompts (r=0).
            # Sort longest-first so even on OOM fallback (25/16/8), prompt_padded_len >= 3500!
            r0_tasks = expand_panel_tasks(
                panel_manifest,
                n_repeats=1,
                config_name=f"smoke_kv_{self.quant_mode}",
                max_new_tokens=MAX_NEW_TOKENS,
            )
            r0_ids, r0_tok_info = _pretokenize_tasks(
                r0_tasks, templates, self.tokenizer, max_new_tokens=MAX_NEW_TOKENS
            )
            paired_longest = sorted(
                zip(r0_tasks, r0_ids, strict=True),
                key=lambda pair: (-len(pair[1]), str(pair[0]["perturbation_id"])),
            )

            probe_attempts: list[dict[str, Any]] = []
            selected_probe: dict[str, Any] | None = None
            for cand_bs in SMOKE_BATCH_CANDIDATES:
                eff_bs = min(cand_bs, len(paired_longest))
                sub_tasks = [p[0] for p in paired_longest[:eff_bs]]
                sub_ids = [p[1] for p in paired_longest[:eff_bs]]
                probe_seed_1 = compute_config_batch_seed(
                    f"smoke_kv1_{self.quant_mode}", eff_bs, str(sub_tasks[0]["prompt_sha256"])
                )
                probe_seed_32 = compute_config_batch_seed(
                    f"smoke_kv32_{self.quant_mode}", eff_bs, str(sub_tasks[0]["prompt_sha256"])
                )
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)
                try:
                    _, t_1step, pad_len = self._generate_batch_once(
                        sub_tasks,
                        sub_ids,
                        pad_token_id=pad_id,
                        bos_token_id=bos_id,
                        stop_token_ids=stop_ids,
                        max_new_tokens=1,
                        min_new_tokens=1,
                        do_sample=True,
                        batch_seed=probe_seed_1,
                    )
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(0)
                    _, t_32step, _ = self._generate_batch_once(
                        sub_tasks,
                        sub_ids,
                        pad_token_id=pad_id,
                        bos_token_id=bos_id,
                        stop_token_ids=stop_ids,
                        max_new_tokens=SMOKE_PROBE_DECODE_STEPS,
                        min_new_tokens=SMOKE_PROBE_DECODE_STEPS,
                        do_sample=True,
                        batch_seed=probe_seed_32,
                    )
                    peak_alloc = float(torch.cuda.max_memory_allocated(0) / (1024.0**3))
                    peak_res = float(torch.cuda.max_memory_reserved(0) / (1024.0**3))
                    sec_per_step = max(
                        1e-6, (t_32step - t_1step) / float(SMOKE_PROBE_DECODE_STEPS - 1)
                    )
                    prefill_sec = max(0.0, t_1step - sec_per_step)
                    attempt = {
                        "batch_size": eff_bs,
                        "status": "ok",
                        "prompt_padded_len": int(pad_len),
                        "min_prompt_len_in_batch": int(min(len(x) for x in sub_ids)),
                        "realistic_kv_ge_3500": bool(pad_len >= SMOKE_MIN_REALISTIC_PROMPT_TOKENS),
                        "t_1step_sec": float(t_1step),
                        "t_32step_sec": float(t_32step),
                        "prefill_sec": float(prefill_sec),
                        "sec_per_step": float(sec_per_step),
                        "decode_tokens_per_sec": float(eff_bs / sec_per_step),
                        "vram_peak_allocated_gb": peak_alloc,
                        "vram_peak_reserved_gb": peak_res,
                        "error": None,
                    }
                    probe_attempts.append(attempt)
                    # If B=50 exceeded safe 36 GB headroom at step 32, also test B=25 for safety.
                    if selected_probe is None:
                        selected_probe = dict(attempt)
                        selected_probe["recommended_run_batch_size"] = eff_bs
                        if eff_bs == 50 and peak_alloc > SAFE_BATCH50_PEAK_VRAM_GB:
                            continue
                        break
                    else:
                        # Prefer B=25 when B=50 exceeded SAFE_BATCH50_PEAK_VRAM_GB.
                        selected_probe = dict(attempt)
                        selected_probe["recommended_run_batch_size"] = eff_bs
                        break
                except Exception as exc:
                    torch.cuda.empty_cache()
                    probe_attempts.append(
                        {
                            "batch_size": eff_bs,
                            "status": "oom_or_error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

            if selected_probe is None:
                raise RuntimeError(
                    f"All realistic-KV throughput probe batch sizes failed for {self.quant_mode}: "
                    f"{probe_attempts}"
                )

            vram_peak_alloc = max(
                self.vram_load_peak_allocated_gb,
                float(selected_probe["vram_peak_allocated_gb"]),
            )
            vram_peak_res = max(
                self.vram_model_reserved_gb,
                float(selected_probe["vram_peak_reserved_gb"]),
            )

            def _agg_validity(recs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
                tot_tok = sum(int(r["validity"]["n_tokens"]) for r in recs)
                tot_syn = sum(int(r["validity"]["n_syntax_valid"]) for r in recs)
                tot_voc = sum(int(r["validity"]["n_vocab_valid"]) for r in recs)
                n_emp = sum(1 for r in recs if bool(r["validity"]["is_empty"]))
                return {
                    "n_prompts": len(recs),
                    "n_empty": int(n_emp),
                    "total_tokens": int(tot_tok),
                    "syntax_valid_rate": float(tot_syn / tot_tok) if tot_tok > 0 else 0.0,
                    "vocab_valid_rate": float(tot_voc / tot_tok) if tot_tok > 0 else 0.0,
                }

            return dict(
                sanitize_json_payload(
                    {
                        "quant_mode": self.quant_mode,
                        "status": "ok",
                        "error": None,
                        "gpu_name": self.gpu_name,
                        "package_versions": self.package_versions,
                        "tokenizer_info": r0_tok_info,
                        "model_load_time_s": float(self.model_load_time_s),
                        "smoke_wall_time_s": float(time.perf_counter() - t_smoke0),
                        "vram_model_allocated_gb": float(self.vram_model_allocated_gb),
                        "vram_model_reserved_gb": float(self.vram_model_reserved_gb),
                        "vram_load_peak_allocated_gb": float(self.vram_load_peak_allocated_gb),
                        "vram_peak_allocated_gb": float(vram_peak_alloc),
                        "vram_peak_reserved_gb": float(vram_peak_res),
                        "audit": self.audit,
                        "greedy_probe": {
                            "max_new_tokens": SMOKE_GREEDY_MAX_NEW_TOKENS,
                            "elapsed_sec": float(greedy_elapsed),
                            "validity_summary": _agg_validity(greedy_records),
                            "records": greedy_records,
                        },
                        "sampling_probe": {
                            "max_new_tokens": SMOKE_SAMPLING_MAX_NEW_TOKENS,
                            "elapsed_sec": float(sample_elapsed),
                            "validity_summary": _agg_validity(sample_records),
                            "records": sample_records,
                        },
                        "throughput_probe": selected_probe,
                        "throughput_probe_attempts": probe_attempts,
                    }
                )
            )

        @modal.method()
        def run_benchmark_configs(
            self,
            config_names: list[str],
            *,
            n_repeats: int,
            batch_size: int,
            resume: bool = True,
        ) -> dict[str, Any]:
            """Execute full Gate 5 generation for ``config_names`` inside this warm container."""
            import torch

            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_S3B_PREFIX
            panel_manifest = json.loads(
                (staging_root / "manifests" / "panel_manifest.json").read_text("utf-8")
            )
            templates = json.loads(
                (staging_root / "manifests" / "templates_subset.json").read_text("utf-8")
            )

            eff_bs = max(1, int(batch_size))
            per_config_summary: dict[str, Any] = {}
            torch.cuda.reset_peak_memory_stats(0)

            for cfg_name in config_names:
                out_jsonl = staging_root / "runs" / f"{cfg_name}.jsonl"
                if resume:
                    done_hashes = load_completed_prompt_hashes(out_jsonl)
                else:
                    done_hashes = set()
                    if out_jsonl.exists():
                        out_jsonl.unlink()
                        staging_vol.commit()

                all_tasks = expand_panel_tasks(
                    panel_manifest,
                    n_repeats=int(n_repeats),
                    config_name=cfg_name,
                    max_new_tokens=MAX_NEW_TOKENS,
                )
                pending = [t for t in all_tasks if str(t["prompt_sha256"]) not in done_hashes]
                skipped_resumed = len(all_tasks) - len(pending)

                if not pending:
                    per_config_summary[cfg_name] = {
                        "config_name": cfg_name,
                        "status": "ok",
                        "n_total_tasks": len(all_tasks),
                        "skipped_resumed": skipped_resumed,
                        "completed_this_run": 0,
                        "errors_this_run": 0,
                        "total_generated_tokens": 0,
                        "generation_wall_time_s": 0.0,
                        "tokens_per_s": 0.0,
                        "n_batches": 0,
                    }
                    continue

                # Length-bucketed static batching: isolate tahoe_native (sorted by S2B length
                # so short batches terminate early) and put tahoe_renorm ahead of k562_crispr
                # to minimize left-padding overhead. Zero mathematical bias (independent seeds).
                task_batches = order_tasks_for_length_bucketed_batches(pending, eff_bs)
                ordered_pending = [t for batch in task_batches for t in batch]
                all_input_ids, tok_info = _pretokenize_tasks(
                    ordered_pending, templates, self.tokenizer, max_new_tokens=MAX_NEW_TOKENS
                )
                pad_id = int(tok_info["pad_token_id"])
                bos_id = tok_info["bos_token_id"]
                stop_ids = list(tok_info["stop_token_ids"])

                id_by_sha = {
                    str(t["prompt_sha256"]): ids
                    for t, ids in zip(ordered_pending, all_input_ids, strict=True)
                }
                batches: list[list[tuple[dict[str, Any], list[int]]]] = [
                    [(t, id_by_sha[str(t["prompt_sha256"])]) for t in batch]
                    for batch in task_batches
                ]

                gen_wall_s = 0.0
                total_gen_toks = 0
                completed_ok = 0
                errors_n = 0

                for b_idx, batch_pairs in enumerate(batches):
                    def _run_sub(
                        sub_pairs: Sequence[tuple[dict[str, Any], list[int]]],
                        sub_tag: str,
                        _b_idx: int = b_idx,
                        _cfg_name: str = cfg_name,
                        _pad_id: int = pad_id,
                        _bos_id: int | None = bos_id,
                        _stop_ids: list[int] = stop_ids,
                    ) -> list[dict[str, Any]]:
                        nonlocal gen_wall_s
                        s_tasks = [p[0] for p in sub_pairs]
                        s_ids = [p[1] for p in sub_pairs]
                        b_seed = compute_config_batch_seed(
                            _cfg_name,
                            _b_idx,
                            str(s_tasks[0]["prompt_sha256"]),
                            sub_batch_tag="" if sub_tag == "root" else sub_tag,
                        )
                        recs, elapsed, _ = self._generate_batch_once(
                            s_tasks,
                            s_ids,
                            pad_token_id=_pad_id,
                            bos_token_id=_bos_id,
                            stop_token_ids=_stop_ids,
                            max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=True,
                            batch_seed=b_seed,
                            include_token_ids=False,
                        )
                        gen_wall_s += elapsed
                        return recs

                    def _make_err(
                        pair: tuple[dict[str, Any], list[int]],
                        exc: BaseException,
                    ) -> dict[str, Any]:
                        task, orig_ids = pair
                        return {
                            "task_id": task["task_id"],
                            "config_name": task["config_name"],
                            "quant_mode": self.quant_mode,
                            "stratum": task["stratum"],
                            "context_id": task["context_id"],
                            "branch": task["branch"],
                            "decoder_name": task["decoder_name"],
                            "perturbation_id": task["perturbation_id"],
                            "name": task["name"],
                            "modality": task["modality"],
                            "repeat_idx": int(task["repeat_idx"]),
                            "cell_idx": int(task["cell_idx"]),
                            "task_seed": int(task["seed"]),
                            "batch_seed": None,
                            "prompt_sha256": task["prompt_sha256"],
                            "prompt_token_count": len(orig_ids),
                            "prompt_padded_len": len(orig_ids),
                            "batch_size": 1,
                            "generated_token_count": 0,
                            "finish_reason": "error",
                            "raw_text": "",
                            "latency_sec": 0.0,
                            "gpu_name": self.gpu_name,
                            "error": f"{type(exc).__name__}: {exc}",
                        }

                    batch_records = _run_batch_with_oom_halving(
                        batch_pairs,
                        _run_sub,
                        _make_err,
                        cleanup_fn=torch.cuda.empty_cache,
                    )
                    append_jsonl_records(out_jsonl, batch_records)
                    staging_vol.commit()

                    for rec in batch_records:
                        if rec.get("error"):
                            errors_n += 1
                        else:
                            completed_ok += 1
                            total_gen_toks += int(rec["generated_token_count"])

                per_config_summary[cfg_name] = {
                    "config_name": cfg_name,
                    "status": "ok" if errors_n == 0 else "completed_with_errors",
                    "n_total_tasks": len(all_tasks),
                    "skipped_resumed": skipped_resumed,
                    "completed_this_run": completed_ok,
                    "errors_this_run": errors_n,
                    "total_generated_tokens": int(total_gen_toks),
                    "generation_wall_time_s": float(gen_wall_s),
                    "tokens_per_s": float(total_gen_toks / gen_wall_s) if gen_wall_s > 0.0 else 0.0,
                    "n_batches": len(batches),
                    "batch_size_requested": eff_bs,
                }

            vram_peak_alloc = max(
                self.vram_load_peak_allocated_gb,
                float(torch.cuda.max_memory_allocated(0) / (1024.0**3)),
            )
            vram_peak_res = max(
                self.vram_model_reserved_gb,
                float(torch.cuda.max_memory_reserved(0) / (1024.0**3)),
            )
            return dict(
                sanitize_json_payload(
                    {
                        "quant_mode": self.quant_mode,
                        "gpu_name": self.gpu_name,
                        "package_versions": self.package_versions,
                        "model_load_time_s": float(self.model_load_time_s),
                        "vram_model_allocated_gb": float(self.vram_model_allocated_gb),
                        "vram_peak_allocated_gb": float(vram_peak_alloc),
                        "vram_peak_reserved_gb": float(vram_peak_res),
                        "audit_passed": bool(self.audit["passed"]),
                        "configs": per_config_summary,
                    }
                )
            )

    def _upload_s3b_manifests(work_dir: Path) -> None:
        panel_path = work_dir / "panel_manifest.json"
        tpl_path = work_dir / "templates_subset.json"
        if not panel_path.is_file() or not tpl_path.is_file():
            raise FileNotFoundError(
                f"Gate 5 manifests not found in {work_dir}. Run `--stage plan` first."
            )
        with staging_vol.batch_upload(force=True) as batch:
            batch.put_file(str(panel_path), f"/{STAGING_S3B_PREFIX}/manifests/panel_manifest.json")
            batch.put_file(str(tpl_path), f"/{STAGING_S3B_PREFIX}/manifests/templates_subset.json")
        print(
            f"[S3B staging] Uploaded panel_manifest.json & templates_subset.json to "
            f"{STAGING_VOLUME_NAME}:/{STAGING_S3B_PREFIX}/manifests/"
        )

    def _download_staging_file(remote_relpath: str, local_dest: Path) -> bool:
        try:
            chunks = list(staging_vol.read_file(remote_relpath))
        except FileNotFoundError:
            return False
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        local_dest.write_bytes(b"".join(chunks))
        return True

    def _download_run_jsonls(work_dir: Path, config_names: Sequence[str]) -> dict[str, bool]:
        downloaded: dict[str, bool] = {}
        for cfg in config_names:
            ok = _download_staging_file(
                f"{STAGING_S3B_PREFIX}/runs/{cfg}.jsonl",
                work_dir / "runs" / f"{cfg}.jsonl",
            )
            downloaded[cfg] = ok
            print(f"[S3B download] {cfg}.jsonl -> {'OK' if ok else 'MISSING'}")
        return downloaded

    def _parse_quant_modes_csv(configs_csv: str) -> list[str]:
        modes: list[str] = []
        for raw in configs_csv.split(","):
            m = raw.strip().lower()
            if not m:
                continue
            if m not in QUANT_MODES:
                raise ValueError(f"Unsupported quant mode {m!r}; expected subset of {QUANT_MODES}")
            if m not in modes:
                modes.append(m)
        if not modes:
            raise ValueError("At least one quant mode must be specified")
        return modes

    @app.local_entrypoint()
    def main(
        stage: str = "plan",
        configs: str = "bf16,int8,nf4",
        n_repeats: int = 0,
        batch_size: int = 0,
        max_budget_usd: str = "3.80",
        gpu: str = DEFAULT_GPU,
        resume: bool = True,
        work_dir: str = str(DEFAULT_WORK_DIR),
        catalog_dir: str = str(DEFAULT_CATALOG_DIR),
        s2b_templates: str = str(DEFAULT_S2B_TEMPLATES_PATH),
        indices_root: str = str(DEFAULT_INDICES_ROOT),
        output: str = str(DEFAULT_BENCHMARK_OUTPUT),
        artifacts_dir: str = "",
    ) -> None:
        """Modal CLI entrypoint for Gate 5 stages: ``plan | smoke | run | download | analyze``."""
        norm_stage = stage.strip().lower().replace("-", "_")
        if norm_stage not in SUPPORTED_STAGES:
            raise ValueError(f"Unsupported --stage {stage!r}; expected one of {SUPPORTED_STAGES}")

        w_dir = Path(work_dir)
        c_dir = Path(catalog_dir)
        s2b_tpl_path = Path(s2b_templates) if s2b_templates.strip() else None
        i_root = Path(indices_root)
        out_path = Path(output)
        a_dir = Path(artifacts_dir) if artifacts_dir.strip() else None
        selected_modes = _parse_quant_modes_csv(configs)

        if norm_stage == "plan":
            summary = plan_gate5_panel(
                catalog_dir=c_dir,
                s2b_templates_path=s2b_tpl_path,
                work_dir=w_dir,
                artifacts_dir=a_dir,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return

        if norm_stage == "smoke":
            if not (w_dir / "panel_manifest.json").is_file():
                plan_gate5_panel(
                    catalog_dir=c_dir,
                    s2b_templates_path=s2b_tpl_path,
                    work_dir=w_dir,
                    artifacts_dir=a_dir,
                )
            _upload_s3b_manifests(w_dir)
            templates = json.loads((w_dir / "templates_subset.json").read_text("utf-8"))
            vocabs = get_template_gene_vocabs(templates)
            vocab_by_dec = {
                "tahoe": frozenset(vocabs["tahoe"]),
                "k562": frozenset(vocabs["k562"]),
            }

            smoke_path = w_dir / "smoke_results.json"
            smoke_configs: dict[str, dict[str, Any]] = {}
            if smoke_path.is_file() and set(selected_modes) != set(QUANT_MODES):
                existing_smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
                for prev_k, prev_v in (existing_smoke.get("configs") or {}).items():
                    if prev_k not in selected_modes and prev_v.get("status") == "ok":
                        smoke_configs[prev_k] = dict(prev_v)

            with quant_app.run():
                for q_mode in selected_modes:
                    print(f"[S3B smoke] Launching {q_mode} on {gpu} (timeout=1800s)...")
                    try:
                        worker_cls = QuantBenchWorker.with_options(
                            gpu=gpu,
                            timeout=1800,
                            scaledown_window=60,
                            retries=modal.Retries(max_retries=0),
                        )
                        worker = worker_cls(quant_mode=q_mode)
                        res = worker.run_smoke_probe.remote()
                        smoke_configs[q_mode] = dict(res)
                        tp = res["throughput_probe"]
                        print(
                            f"[S3B smoke] {q_mode}: audit=PASS, "
                            f"load={res['model_load_time_s']:.1f}s, "
                            f"vram_model={res['vram_model_allocated_gb']:.2f}GB, "
                            f"vram_peak={res['vram_peak_allocated_gb']:.2f}GB, "
                            f"bs={tp['batch_size']} (rec={tp['recommended_run_batch_size']}), "
                            f"pad_len={tp['prompt_padded_len']}, "
                            f"prefill={tp['prefill_sec']:.2f}s, "
                            f"sec/step={tp['sec_per_step']:.4f}s"
                        )
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        print(f"[S3B smoke] {q_mode} FAILED: {err_msg}", file=sys.stderr)
                        smoke_configs[q_mode] = {
                            "quant_mode": q_mode,
                            "status": "failed",
                            "error": err_msg,
                        }

            # Compute greedy head/PLE fidelity vs bf16 on CPU.
            greedy_comparison: dict[str, Any] = {}
            bf16_smoke = smoke_configs.get("bf16")
            if bf16_smoke and bf16_smoke.get("status") == "ok":
                ref_greedy = bf16_smoke["greedy_probe"]["records"]
                for q_mode in ("int8", "nf4"):
                    q_smoke = smoke_configs.get(q_mode)
                    if not q_smoke or q_smoke.get("status") != "ok":
                        continue
                    q_greedy = q_smoke["greedy_probe"]["records"]
                    per_prompt = [
                        compute_greedy_fidelity(
                            r_rec, q_rec, vocab_by_dec[str(r_rec["decoder_name"])]
                        )
                        for r_rec, q_rec in zip(ref_greedy, q_greedy, strict=True)
                    ]
                    greedy_comparison[q_mode] = {
                        "mean_exact_prefix_match_tokens": float(
                            np.mean([p["exact_prefix_match_tokens"] for p in per_prompt])
                        ),
                        "mean_exact_prefix_match_genes": float(
                            np.mean([p["exact_prefix_match_genes"] for p in per_prompt])
                        ),
                        "mean_token_position_agreement": float(
                            np.mean([p["token_position_agreement"] for p in per_prompt])
                        ),
                        "mean_top50_signed_jaccard": float(
                            np.mean([p["top50_signed_jaccard"] for p in per_prompt])
                        ),
                        "mean_top50_rbo_09_norm": float(
                            np.mean([p["top50_rbo_09_norm"] for p in per_prompt])
                        ),
                        "mean_top50_rbo_09_raw": float(
                            np.mean([p["top50_rbo_09_raw"] for p in per_prompt])
                        ),
                        "per_prompt": per_prompt,
                    }

            projections = compute_smoke_cost_projections(
                smoke_configs,
                gpu=gpu,
                budget_cap_usd=float(max_budget_usd),
            )
            smoke_gpu_sec = sum(
                float(c.get("model_load_time_s", 0.0)) + float(c.get("smoke_wall_time_s", 0.0))
                for c in smoke_configs.values()
                if c.get("status") == "ok"
            )
            smoke_est_usd = (smoke_gpu_sec / 3600.0) * float(
                GPU_HOURLY_USD.get(gpu, GPU_HOURLY_USD[DEFAULT_GPU])
            )

            smoke_payload = sanitize_json_payload(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "gpu": gpu,
                    "bnb_skip_modules": list(BNB_SKIP_MODULES),
                    "smoke_estimated_gpu_seconds": float(smoke_gpu_sec),
                    "smoke_estimated_gross_usd": float(smoke_est_usd),
                    "configs": smoke_configs,
                    "greedy_comparison_vs_bf16": greedy_comparison,
                    "cost_projections": projections,
                }
            )
            smoke_path = w_dir / "smoke_results.json"
            smoke_path.write_text(
                json.dumps(smoke_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"[S3B smoke] Saved {smoke_path} (est. smoke cost=${smoke_est_usd:.3f})")
            print(
                f"[S3B smoke] Projection summary: {projections['rationale']}"
            )
            return

        if norm_stage == "run":
            smoke_path = w_dir / "smoke_results.json"
            if not smoke_path.is_file():
                raise FileNotFoundError(
                    f"Missing {smoke_path}. Run `--stage smoke` first before `--stage run`."
                )
            smoke_data = json.loads(smoke_path.read_text(encoding="utf-8"))
            smoke_cfgs = smoke_data.get("configs") or {}
            for q_mode in selected_modes:
                cfg_s = smoke_cfgs.get(q_mode) or {}
                if cfg_s.get("status") != "ok" or not (cfg_s.get("audit") or {}).get("passed"):
                    raise RuntimeError(
                        f"Pre-flight abort: smoke audit did not pass for {q_mode!r}"
                    )

            proj = compute_smoke_cost_projections(
                smoke_cfgs, gpu=gpu, budget_cap_usd=float(max_budget_usd)
            )
            rec_n = proj.get("recommended_n_repeats")
            eff_n_rep = (
                int(n_repeats) if int(n_repeats) > 0 else (int(rec_n) if rec_n else 0)
            )
            if eff_n_rep < 1:
                raise RuntimeError(
                    f"Pre-flight budget abort: {proj.get('rationale', 'No safe n_repeats')}"
                )

            cap_usd = float(max_budget_usd)
            proj_entry = proj["by_n_repeats"].get(str(eff_n_rep))
            if proj_entry is not None:
                proj_usd = float(proj_entry["total_projected_gross_usd"])
                if proj_usd > cap_usd:
                    raise RuntimeError(
                        f"Pre-flight budget abort: n_repeats={eff_n_rep} worst-case projection "
                        f"${proj_usd:.2f} exceeds --max-budget-usd ${cap_usd:.2f}"
                    )
                print(
                    f"[S3B run] Pre-flight PASS: n_repeats={eff_n_rep}, worst-case projection="
                    f"${proj_usd:.2f} <= ${cap_usd:.2f}"
                )

            _upload_s3b_manifests(w_dir)
            container_jobs: list[tuple[str, list[str], int]] = []
            for q_mode in selected_modes:
                cfg_names = ["bf16_ref", "bf16_ceiling"] if q_mode == "bf16" else [q_mode]
                bs_rec = int(
                    smoke_cfgs[q_mode]["throughput_probe"]["recommended_run_batch_size"]
                )
                eff_bs = int(batch_size) if int(batch_size) > 0 else bs_rec
                container_jobs.append((q_mode, cfg_names, eff_bs))

            run_results: dict[str, Any] = {}
            all_cfg_names: list[str] = []
            with quant_app.run():
                spawned: list[tuple[str, Any]] = []
                for q_mode, cfg_names, eff_bs in container_jobs:
                    all_cfg_names.extend(cfg_names)
                    print(
                        f"[S3B run] Spawning {q_mode} container for {cfg_names} "
                        f"(n_repeats={eff_n_rep}, batch_size={eff_bs}, resume={resume}, "
                        f"timeout=5400s)..."
                    )
                    worker_cls = QuantBenchWorker.with_options(
                        gpu=gpu,
                        timeout=5400,
                        scaledown_window=60,
                        retries=modal.Retries(max_retries=0),
                    )
                    worker = worker_cls(quant_mode=q_mode)
                    call = worker.run_benchmark_configs.spawn(
                        cfg_names,
                        n_repeats=eff_n_rep,
                        batch_size=eff_bs,
                        resume=bool(resume),
                    )
                    spawned.append((q_mode, call))

                for q_mode, call in spawned:
                    res = call.get()
                    run_results[q_mode] = dict(res)
                    print(f"[S3B run] Completed {q_mode}: {json.dumps(res['configs'])}")

            downloaded = _download_run_jsonls(w_dir, all_cfg_names)
            total_gpu_sec = sum(
                float(r.get("model_load_time_s", 0.0))
                + sum(
                    float(c.get("generation_wall_time_s", 0.0))
                    for c in (r.get("configs") or {}).values()
                )
                for r in run_results.values()
            )
            hourly_usd = float(GPU_HOURLY_USD.get(gpu, GPU_HOURLY_USD[DEFAULT_GPU]))
            run_summary_payload = sanitize_json_payload(
                {
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "gpu": gpu,
                    "n_repeats": eff_n_rep,
                    "resume": bool(resume),
                    "total_active_gpu_seconds": float(total_gpu_sec),
                    "total_active_gpu_hours": float(total_gpu_sec / 3600.0),
                    "estimated_gross_usd": float((total_gpu_sec / 3600.0) * hourly_usd),
                    "downloaded_files": downloaded,
                    "containers": run_results,
                }
            )
            run_sum_path = w_dir / "run_summary.json"
            run_sum_path.write_text(
                json.dumps(run_summary_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(
                f"[S3B run] Saved {run_sum_path} "
                f"(active GPU={total_gpu_sec / 60.0:.1f} min, "
                f"est. gross=${run_summary_payload['estimated_gross_usd']:.2f})"
            )
            return

        if norm_stage == "download":
            _download_run_jsonls(w_dir, RUN_CONFIG_NAMES)
            return

        if norm_stage == "analyze":
            rep = run_gate5_analysis(
                input_dir=w_dir,
                output_path=out_path,
                indices_root=i_root,
                artifacts_dir=a_dir,
                n_repeats=int(n_repeats) if int(n_repeats) > 0 else None,
            )
            print(
                f"[S3B analyze] Saved {out_path} | "
                f"recommended={rep['gate5_decision']['recommended_local_quantization']}"
            )
            return


# ---------------------------------------------------------------------------
# Pure-CPU CLI Entrypoint (Zero-Modal, Zero-PyTorch)
# ---------------------------------------------------------------------------


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PhenoCel Gate 5 quantization benchmark (plan / analyze in pure CPU)."
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=list(SUPPORTED_STAGES),
        help="Stage to run ('plan' or 'analyze' locally; 'smoke'/'run'/'download' via modal run).",
    )
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--s2b-templates", type=Path, default=DEFAULT_S2B_TEMPLATES_PATH)
    parser.add_argument("--indices-root", type=Path, default=DEFAULT_INDICES_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_BENCHMARK_OUTPUT)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--n-repeats", type=int, default=0)
    return parser.parse_args(list(argv) if argv is not None else None)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CPU stages cleanly without requiring Modal or PyTorch."""
    args = parse_cli_args(argv)
    stage = args.stage.strip().lower()

    if stage in {"smoke", "run", "download"}:
        print(
            f"Stage {stage!r} requires Modal. Invoke via "
            "`uv run --no-sync --with 'modal>=0.64' modal run "
            f"scripts/benchmark_quantization.py --stage {stage}`.",
            file=sys.stderr,
        )
        return 2

    if stage == "plan":
        summary = plan_gate5_panel(
            catalog_dir=args.catalog_dir,
            s2b_templates_path=args.s2b_templates,
            work_dir=args.work_dir,
            artifacts_dir=args.artifacts_dir,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if stage == "analyze":
        in_dir = args.input_dir if args.input_dir is not None else args.work_dir
        rep = run_gate5_analysis(
            input_dir=in_dir,
            output_path=args.output,
            indices_root=args.indices_root,
            artifacts_dir=args.artifacts_dir,
            n_repeats=int(args.n_repeats) if int(args.n_repeats) > 0 else None,
        )
        print(
            f"[S3B analyze] Saved {args.output} | "
            f"recommended={rep['gate5_decision']['recommended_local_quantization']}"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
