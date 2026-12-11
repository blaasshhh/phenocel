"""Modal GPU Empirical Decision Gate ``V2-Gate-B3`` (``Drug name -> COMPOUND_001`` ablation).

Evaluates whether ``google/cellgemma-e4b`` genuinely conditions on anonymous canonical
``SMILES`` structures or relies on memorizing the ``Drug name:`` prompt field.

Experimental design (paired within ONE unified ``vllm==0.34.0`` run on ``1 x NVIDIA L40S``):
- **50 drugs @ ``0.5 uM``** on ``tahoe`` control cells ``cell_idx = 0, 1, 2`` (``n_repeats = 3``):
  - **Stratum A (``intracellular_oncology``, ``n = 25``):**
    - ``20`` ``seen_in_tahoe`` (exact Gate C oncology panel)
    - ``5`` ``unseen_in_tahoe_and_l1000`` (``Launched``, RDKit desalted ``InChIKey-14``
      verified disjoint from BOTH Tahoe-100M ``drug_metadata.parquet`` AND L1000
      ``compoundinfo_beta.txt`` + ``l1000_mean_cp_catalog.json.gz``)
  - **Stratum B (``rest``, ``n = 25``):**
    - ``20`` ``seen_in_tahoe`` (exact Gate C ``neuro_cardiovascular`` + ``anti_infective_other``)
    - ``5`` ``unseen_in_tahoe_and_l1000`` (``Launched``, ``InChIKey-14`` verified)
- **Paired branches (300 tasks = 50 x 2 x 3, plus 4-task smoke panel):**
  - ``named``: ``Drug name: <drug_name>\\nDrug SMILES: <canonical_smiles>\\nConcentration: 0.5 uM``
  - ``anon_compound_001``:
    ``Drug name: COMPOUND_001\\nDrug SMILES: <IDENTICAL canonical_smiles>\\nConcentration: 0.5 uM``

Architect Adjustments strictly enforced:
1. **Cumulative budget cap (``smoke + run <= $0.50``):** ``--stage run`` reads actual
   ``smoke_gross_usd`` from ``.cache/v2_s0/b3/smoke_results.json``, subtracts it from
   ``--max-budget-usd`` (default ``0.50``) to compute ``remaining_budget_usd``, and
   enforces the cumulative cap in BOTH pre-flight projection and the mid-run GPU timer guard.
2. **Strict cell-disjoint ``i != j`` metrics + ``anon_vs_anon (i != j)`` + magnitude/length shift:**
   Evaluates ``named_vs_named (i != j)`` (stochastic ceiling), ``named_vs_anon (i != j)``
   (cross-branch fidelity), AND ``anon_vs_anon (i != j)`` (intra-anon consistency) across
   intra-stratum ``PDS_cos(residual_delta)``, ``DES`` (Top-100 & Top-150 sign concordance),
   ``delta_spearman(residual_delta)``, ``delta_spearman(predicted_lfc)``, ``Top-50 RBO_0.9``,
   ``Top-50 Jaccard``, Stage 1 token/DEG count shifts, ``stage2_l2_norm`` shift, decoupled
   Szalai ``acute_stress_z`` / ``prolif_arrest_z`` shifts, and a free ``$0`` cross-run
   reproducibility audit against ``.cache/v2_gates_gpu/runs/v2_g2_outputs.jsonl``.

Strict module invariants:
- NO ``from __future__ import annotations`` (required by ``modal==1.7.0`` runtime evaluation).
- ZERO unconditional top-level imports of ``torch``, ``transformers``, ``vllm``, ``modal``,
  ``h5py``, ``rdkit``, ``duckdb``, ``pandas``, ``sklearn``, ``phenocel.*``, ``pyarrow``,
  ``scipy``, ``huggingface_hub``, or ``httpx``.
- STRICTLY FORBIDDEN to compute or emit global absolute-expression Pearson anywhere.
"""

import argparse
import contextlib
import csv
import gzip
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
# Pinned model, sampling, budget, and Modal infrastructure constants
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"
SERVING_ENGINE: Final[str] = "vllm==0.34.0"

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"
STAGING_VOLUME_NAME: Final[str] = "phenocel-index-staging"
STAGING_MOUNT_PATH: Final[str] = "/staging"
STAGING_B3_PREFIX: Final[str] = "v2_s0_b3"

DEFAULT_WORK_DIR: Final[Path] = Path(".cache/v2_s0/b3")
DEFAULT_OUTPUT: Final[Path] = Path("benchmarks/v2_gate_b3.json")
DEFAULT_V2_CACHE: Final[Path] = Path(".cache/v2_gates")
DEFAULT_S3C_CACHE: Final[Path] = Path(".cache/s3c/v0.1")
DEFAULT_CATALOG_DIR: Final[Path] = Path(".cache/catalogs/v0.1")
DEFAULT_INDICES_ROOT: Final[Path] = Path(".cache/indices")
DEFAULT_V2_G2_OUTPUTS: Final[Path] = Path(".cache/v2_gates_gpu/runs/v2_g2_outputs.jsonl")

DEFAULT_GPU: Final[str] = "L40S"
L40S_HOURLY_USD: Final[float] = 1.95
GPU_HOURLY_USD: Final[dict[str, float]] = {
    "L40S": L40S_HOURLY_USD,
    "A100": 2.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
}
DEFAULT_MAX_BUDGET_USD: Final[float] = 0.50
V2G2_VERIFIED_L40S_TOK_S: Final[float] = 1477.97
V2G2_EMPIRICAL_0_5_UM_MEAN_TOKENS: Final[float] = 2101.0
S2B_VERIFIED_L40S_TOK_S: Final[float] = 1679.0
BUDGET_SAFETY_MARGIN: Final[float] = 1.20
ROOFLINE_BATCH_EFFICIENCY: Final[float] = 0.35
TEARDOWN_BUDGET_RESERVE_USD: Final[float] = 0.02

MAX_MODEL_LEN: Final[int] = 12288
MAX_NEW_TOKENS: Final[int] = 4096
SAMPLING_TEMPERATURE: Final[float] = 0.7
SAMPLING_TOP_P: Final[float] = 0.95
SAMPLING_TOP_K: Final[int] = 64
N_REPEATS: Final[int] = 3
CELL_INDICES: Final[tuple[int, ...]] = (0, 1, 2)
DEFAULT_CHECKPOINT_TASKS: Final[int] = 100

CONCENTRATION_UM: Final[float] = 0.5
ANON_DRUG_NAME: Final[str] = "COMPOUND_001"
BRANCH_NAMED: Final[str] = "named"
BRANCH_ANON: Final[str] = "anon_compound_001"
BOOTSTRAP_N_RESAMPLES: Final[int] = 2000
BOOTSTRAP_SEED: Final[int] = 20261211

COSINE_EPS: Final[float] = 1e-12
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
# Exact 50-drug Panel Seed Specification (25 intracellular_oncology + 25 rest)
# ---------------------------------------------------------------------------

SEEN_ONCOLOGY_DRUGS: Final[tuple[str, ...]] = (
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
)

UNSEEN_ONCOLOGY_SEED_DRUGS: Final[tuple[str, ...]] = (
    "brigatinib",
    "lorlatinib",
    "niraparib",
    "fruquintinib",
    "icotinib",
)

SEEN_REST_NEURO_CARDIO_DRUGS: Final[tuple[str, ...]] = (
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
)

SEEN_REST_ANTI_INFECTIVE_OTHER_DRUGS: Final[tuple[str, ...]] = (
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
)

UNSEEN_REST_SEED_DRUGS: Final[tuple[str, ...]] = (
    "clarithromycin",
    "fimasartan",
    "naratriptan",
    "methsuximide",
    "zanamivir",
)

# Smoke panel: 2 drugs x 2 branches = 4 tasks (cell_idx=0, repeat_idx=0),
# spanning both domain strata and both seen/unseen exposure groups.
SMOKE_DRUG_KEYS: Final[tuple[str, ...]] = ("bortezomib", "fimasartan")

RETENTION_PASS_THRESHOLD: Final[float] = 0.80
RETENTION_PARTIAL_THRESHOLD: Final[float] = 0.50


class BatchQualityAbortError(RuntimeError):
    """Raised when error or malformed-token rate breaches the double circuit breaker."""


class BudgetLimitAbortError(RuntimeError):
    """Raised when projected or active cumulative GPU spend would exceed ``--max-budget-usd``."""


# ---------------------------------------------------------------------------
# Pure-Python / Pure-NumPy Container-Safe Helpers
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


def reconstruct_turn_prompt(
    task: Mapping[str, Any],
    templates: Mapping[str, Any],
    *,
    verify_sha256: bool = True,
) -> str:
    """Reconstruct exact non-conversational Gemma 4 turn prompt for a small-molecule task."""
    task_label = str(task.get("task_id") or "")
    modality = str(task.get("modality") or "")
    if modality != "small_molecule":
        raise ValueError(f"V2-Gate-B3 supports small_molecule tasks only (got {modality!r})")

    prompt_drug_name = str(task.get("prompt_drug_name") or "").strip()
    smiles = str(task.get("smiles") or "").strip()
    conc = task.get("concentration_um")
    if not prompt_drug_name or not smiles or conc is None:
        raise ValueError(
            f"small_molecule task {task_label!r} missing prompt_drug_name/smiles/concentration_um"
        )
    conc_str = format_concentration_um_pure(float(conc))
    perturbation_text = (
        f"Drug name: {prompt_drug_name}\nDrug SMILES: {smiles}\nConcentration: {conc_str}"
    )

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
        raise ValueError(f"Double <bos> detected in pre-tokenized prompt: [{ids[0]}, {ids[1]}]")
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


def get_tahoe_vocab_from_templates(templates: Mapping[str, Any]) -> list[str]:
    """Extract normalized uppercase Tahoe gene vocabulary list from ``templates.json``."""
    raw = templates["gene_vocabs"]["tahoe"]
    if isinstance(raw, str):
        return raw.split()
    return [str(g).strip().upper() for g in raw]


def parse_and_dedup_stage1(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse Stage 1 ``+GENE``/``-GENE`` tokens with left-to-right first-occurrence-wins dedup."""
    vocab_upper = (
        valid_genes if isinstance(valid_genes, frozenset) else {str(g).upper() for g in valid_genes}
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


def detect_leakage_tokens(raw_text: str) -> list[str]:
    """Return any forbidden control-token or conversational leakage hits in ``raw_text``."""
    lowered = str(raw_text or "").lower()
    return [pat for pat in _LEAKAGE_PATTERNS if pat in lowered]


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
        "branch": str(task["branch"]),
        "panel_key": str(task["panel_key"]),
        "perturbation_id": str(task["perturbation_id"]),
        "drug_name": str(task["drug_name"]),
        "prompt_drug_name": str(task["prompt_drug_name"]),
        "domain_stratum": str(task["domain_stratum"]),
        "exposure_group": str(task["exposure_group"]),
        "modality": str(task["modality"]),
        "decoder_name": str(task["decoder_name"]),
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
                    f"Mid-run cumulative GPU budget guard triggered after commit #{n_commits}: "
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
# Path Hygiene, Strict Finite JSON, and Statistical Helpers (Pure NumPy)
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
            str(k): _sanitize_portable_paths_recursive(v, key_name=str(k)) for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_portable_paths_recursive(v, key_name=key_name) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_portable_paths_recursive(v, key_name=key_name) for v in obj]
    if isinstance(obj, str):
        kl = key_name.lower()
        looks_like_path = (
            kl.endswith(("_path", "_json", "_npz", "_jsonl", "_root", "_dir", "_parquet"))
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


def compute_stage1_reciprocal_weights(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
) -> dict[str, float]:
    """Compute signed reciprocal-rank weights ``w_r = ±1 / log2(r + 1)``."""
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


def signed_jaccard(list_a: Sequence[str], list_b: Sequence[str], top_k: int) -> float:
    """Compute signed Top-k Jaccard similarity ``|A_k ∩ B_k| / |A_k U B_k|``."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k})")
    set_a = set(list_a[:top_k])
    set_b = set(list_b[:top_k])
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def rank_biased_overlap(
    list_a: Sequence[str],
    list_b: Sequence[str],
    *,
    p: float = 0.9,
    depth: int = 50,
) -> float:
    """Return finite-depth normalized ``RBO_p`` (Webber et al., 2010) up to ``depth``."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1) (got {p!r})")
    if depth < 1:
        raise ValueError(f"depth must be >= 1 (got {depth})")

    a = list(list_a[:depth])
    b = list(list_b[:depth])
    eff_depth = min(depth, max(len(a), len(b)))
    if eff_depth == 0:
        return 0.0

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

    return float(max(0.0, min(1.0, weighted_sum / weight_total))) if weight_total > 0.0 else 0.0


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


def _safe_delta_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Pearson correlation strictly on perturbation delta/rank vectors."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    dx = x64 - float(np.mean(x64))
    dy = y64 - float(np.mean(y64))
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(dx, dy)) / denom)))


def _safe_delta_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy Spearman correlation strictly on perturbation delta vectors."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    return _safe_delta_pearson(
        _average_ranks(np.asarray(x, dtype=np.float64)),
        _average_ranks(np.asarray(y, dtype=np.float64)),
    )


def _safe_cosine(x: np.ndarray, y: np.ndarray) -> float:
    """Pure-NumPy cosine similarity returning ``0.0`` on zero norm."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    denom = float(np.linalg.norm(x64) * np.linalg.norm(y64))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(max(-1.0, min(1.0, float(np.dot(x64, y64)) / denom)))


def compute_exact_binary_auroc_pure(scores: np.ndarray, pos_indices: np.ndarray) -> float:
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
    """Compute Perturbation Discrimination Score (PDS) with 1-indexed tie-aware midranks."""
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
    """Compute DES sign concordance and signed DEG Jaccard on residual delta vectors."""
    p = np.asarray(pred_vec, dtype=np.float64).ravel()
    r = np.asarray(ref_vec, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValueError(f"pred_vec shape {p.shape} != ref_vec shape {r.shape}")
    g = int(r.size)
    idx_all = np.arange(g, dtype=np.int64)
    abs_r = np.abs(r)
    abs_p = np.abs(p)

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
            out[f"sign_concordance_top{k_int}"] = float(np.mean(np.sign(p_sub) == np.sign(r_sub)))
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


def compute_symmetric_triarm_cell_comparison(
    named_items: Sequence[Any],
    anon_items: Sequence[Any],
    metric_fn: Callable[[Any, Any], float],
    *,
    directed: bool = False,
) -> dict[str, float | int]:
    """Strict ``i != j`` 3-arm comparison: ``named_vs_named``, ``named_vs_anon``, ``anon_vs_anon``.

    Also emits ``same_cell_i_eq_j_diagnostic`` strictly as a clearly labeled secondary
    diagnostic (confounded by shared control cell ``Source:``).
    """
    n = len(named_items)
    if n != len(anon_items) or n < 2:
        raise ValueError(
            "Tri-arm comparison requires equal lengths >= 2 "
            f"(got {len(named_items)}, {len(anon_items)})"
        )

    if directed:
        nn_vals = [
            float(metric_fn(named_items[i], named_items[j]))
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        aa_vals = [
            float(metric_fn(anon_items[i], anon_items[j]))
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        # pred = anon[i], ref = named[j] for i != j
        na_vals = [
            float(metric_fn(anon_items[i], named_items[j]))
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        same_vals = [float(metric_fn(anon_items[i], named_items[i])) for i in range(n)]
    else:
        nn_vals = [
            float(metric_fn(named_items[i], named_items[j]))
            for i in range(n)
            for j in range(i + 1, n)
        ]
        aa_vals = [
            float(metric_fn(anon_items[i], anon_items[j]))
            for i in range(n)
            for j in range(i + 1, n)
        ]
        na_vals = [
            float(metric_fn(named_items[i], anon_items[j]))
            for i in range(n)
            for j in range(n)
            if i != j
        ]
        same_vals = [float(metric_fn(named_items[i], anon_items[i])) for i in range(n)]

    return {
        "named_vs_named_i_neq_j": float(np.mean(nn_vals)),
        "named_vs_anon_i_neq_j": float(np.mean(na_vals)),
        "anon_vs_anon_i_neq_j": float(np.mean(aa_vals)),
        "same_cell_i_eq_j_diagnostic": float(np.mean(same_vals)),
        "n_named_vs_named_pairs": len(nn_vals),
        "n_named_vs_anon_pairs": len(na_vals),
        "n_anon_vs_anon_pairs": len(aa_vals),
        "n_same_cell_pairs": len(same_vals),
    }


def compute_strict_i_neq_j_pds_triarm(
    named_tensor: np.ndarray,
    anon_tensor: np.ndarray,
    *,
    metric: str = "cosine",
) -> dict[str, Any]:
    """Compute intra-stratum ``PDS_cos(residual_delta)`` across all ``i != j`` cell pairs.

    Inputs have shape ``(K, R, G)`` where ``K`` is the number of drugs in the stratum,
    ``R = 3`` replicates (distinct control cells ``0, 1, 2``), and ``G`` genes.
    Returns per-drug mean PDS across all 6 ordered ``i != j`` pairs for:
    - ``named_vs_named`` (stochastic ceiling)
    - ``named_vs_anon`` (symmetrized average of ``Q=anon_i, R=named_j`` and ``Q=named_i, R=anon_j``)
    - ``anon_vs_anon`` (intra-anon discrimination consistency)
    plus secondary ``same_cell_i_eq_j_diagnostic`` and ``consensus_3rep_diagnostic``.
    """
    n_t = np.asarray(named_tensor, dtype=np.float64)
    a_t = np.asarray(anon_tensor, dtype=np.float64)
    if n_t.ndim != 3 or a_t.ndim != 3 or n_t.shape != a_t.shape:
        raise ValueError(f"Expected matching 3D (K, R, G) tensors, got {n_t.shape} vs {a_t.shape}")
    k, r, _g = n_t.shape
    if k < 2 or r < 2:
        raise ValueError(f"PDS tri-arm requires K >= 2 and R >= 2 (got K={k}, R={r})")

    nn_per_drug = np.zeros(k, dtype=np.float64)
    na_per_drug = np.zeros(k, dtype=np.float64)
    aa_per_drug = np.zeros(k, dtype=np.float64)
    nn_aurocs: list[float] = []
    na_aurocs: list[float] = []
    aa_aurocs: list[float] = []
    nn_top1: list[float] = []
    na_top1: list[float] = []
    aa_top1: list[float] = []

    n_pairs = 0
    for i in range(r):
        for j in range(r):
            if i == j:
                continue
            n_pairs += 1
            res_nn = compute_pds_matrix(n_t[:, i, :], n_t[:, j, :], metric=metric)
            res_aa = compute_pds_matrix(a_t[:, i, :], a_t[:, j, :], metric=metric)
            # Symmetrize named_vs_anon direction over (i, j) so query/reference roles match.
            res_an = compute_pds_matrix(a_t[:, i, :], n_t[:, j, :], metric=metric)
            res_na = compute_pds_matrix(n_t[:, i, :], a_t[:, j, :], metric=metric)

            nn_per_drug += np.asarray(res_nn["per_perturbation_pds"], dtype=np.float64)
            aa_per_drug += np.asarray(res_aa["per_perturbation_pds"], dtype=np.float64)
            na_per_drug += 0.5 * (
                np.asarray(res_an["per_perturbation_pds"], dtype=np.float64)
                + np.asarray(res_na["per_perturbation_pds"], dtype=np.float64)
            )
            nn_aurocs.append(float(res_nn["pairwise_auroc"]))
            aa_aurocs.append(float(res_aa["pairwise_auroc"]))
            na_aurocs.append(
                0.5 * (float(res_an["pairwise_auroc"]) + float(res_na["pairwise_auroc"]))
            )
            nn_top1.append(float(res_nn["top1_accuracy"]))
            aa_top1.append(float(res_aa["top1_accuracy"]))
            na_top1.append(0.5 * (float(res_an["top1_accuracy"]) + float(res_na["top1_accuracy"])))

    nn_per_drug /= float(n_pairs)
    na_per_drug /= float(n_pairs)
    aa_per_drug /= float(n_pairs)

    # Secondary diagnostics: same-cell (i == j) and 3-rep consensus mean.
    same_per_drug = np.zeros(k, dtype=np.float64)
    for i in range(r):
        res_s1 = compute_pds_matrix(a_t[:, i, :], n_t[:, i, :], metric=metric)
        res_s2 = compute_pds_matrix(n_t[:, i, :], a_t[:, i, :], metric=metric)
        same_per_drug += 0.5 * (
            np.asarray(res_s1["per_perturbation_pds"], dtype=np.float64)
            + np.asarray(res_s2["per_perturbation_pds"], dtype=np.float64)
        )
    same_per_drug /= float(r)

    mean_named = np.mean(n_t, axis=1)
    mean_anon = np.mean(a_t, axis=1)
    cons_an = compute_pds_matrix(mean_anon, mean_named, metric=metric)
    cons_na = compute_pds_matrix(mean_named, mean_anon, metric=metric)
    cons_pds_mean = 0.5 * (float(cons_an["mean_pds"]) + float(cons_na["mean_pds"]))

    return {
        "n_drugs": int(k),
        "n_repeats": int(r),
        "n_ordered_i_neq_j_pairs": int(n_pairs),
        "metric": metric,
        "named_vs_named_per_drug": nn_per_drug,
        "named_vs_anon_per_drug": na_per_drug,
        "anon_vs_anon_per_drug": aa_per_drug,
        "same_cell_i_eq_j_per_drug_diagnostic": same_per_drug,
        "pairwise_auroc": {
            "named_vs_named_i_neq_j": _safe_float(np.mean(nn_aurocs)),
            "named_vs_anon_i_neq_j": _safe_float(np.mean(na_aurocs)),
            "anon_vs_anon_i_neq_j": _safe_float(np.mean(aa_aurocs)),
        },
        "top1_accuracy": {
            "named_vs_named_i_neq_j": _safe_float(np.mean(nn_top1)),
            "named_vs_anon_i_neq_j": _safe_float(np.mean(na_top1)),
            "anon_vs_anon_i_neq_j": _safe_float(np.mean(aa_top1)),
        },
        "consensus_3rep_mean_pds_diagnostic": _safe_float(cons_pds_mean),
    }


def _bootstrap_ci_1d(
    values: Sequence[float] | np.ndarray,
    *,
    stat: str = "mean",
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Deterministic 95% percentile bootstrap CI in pure NumPy."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        return {"estimate": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    est = float(np.mean(arr)) if stat == "mean" else float(np.median(arr))
    if n == 1:
        v = _safe_float(est)
        return {"estimate": v, "ci95_low": v, "ci95_high": v}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    samples = arr[idx]
    stats_arr = np.mean(samples, axis=1) if stat == "mean" else np.median(samples, axis=1)
    lo, hi = np.percentile(stats_arr, [2.5, 97.5])
    return {
        "estimate": _safe_float(est),
        "ci95_low": _safe_float(lo),
        "ci95_high": _safe_float(hi),
    }


def _bootstrap_retention_ratio_ci(
    numer: Sequence[float] | np.ndarray,
    denom: Sequence[float] | np.ndarray,
    *,
    baseline_chance: float = 0.0,
    n_resamples: int = BOOTSTRAP_N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Deterministic paired bootstrap 95% CI for ``(mean(numer) - c) / (mean(denom) - c)``."""
    num = np.asarray(numer, dtype=np.float64).ravel()
    den = np.asarray(denom, dtype=np.float64).ravel()
    n = int(num.size)
    if n == 0 or den.size != n:
        return {"ratio": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    def _calc_ratio(nv: float, dv: float) -> float:
        d_adj = dv - baseline_chance
        if abs(d_adj) <= 1e-12:
            return 0.0
        return float((nv - baseline_chance) / d_adj)

    est = _calc_ratio(float(np.mean(num)), float(np.mean(den)))
    if n == 1:
        v = _safe_float(est)
        return {"ratio": v, "ci95_low": v, "ci95_high": v}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    num_means = np.mean(num[idx], axis=1)
    den_means = np.mean(den[idx], axis=1)
    ratios = np.asarray(
        [_calc_ratio(float(nm), float(dm)) for nm, dm in zip(num_means, den_means, strict=True)],
        dtype=np.float64,
    )
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "ratio": _safe_float(est),
        "ci95_low": _safe_float(lo),
        "ci95_high": _safe_float(hi),
    }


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


def _safe_mannwhitneyu(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    alternative: str = "two-sided",
) -> dict[str, float | int | str]:
    """Two-sample Mann-Whitney U test (zero-variance safe, never NaN)."""
    a = np.asarray(x, dtype=np.float64).ravel()
    b = np.asarray(y, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return {
            "alternative": str(alternative),
            "n_x": int(a.size),
            "n_y": int(b.size),
            "median_x": 0.0,
            "median_y": 0.0,
            "statistic": 0.0,
            "pvalue": 1.0,
        }
    from scipy import stats

    res = stats.mannwhitneyu(a, b, alternative=alternative)
    p_val = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    return {
        "alternative": str(alternative),
        "n_x": int(a.size),
        "n_y": int(b.size),
        "median_x": _safe_float(np.median(a)),
        "median_y": _safe_float(np.median(b)),
        "mean_x": _safe_float(np.mean(a)),
        "mean_y": _safe_float(np.mean(b)),
        "statistic": _safe_float(res.statistic),
        "pvalue": _safe_float(max(0.0, min(1.0, p_val))),
    }


def _summarize_scalar_stats(values: Sequence[float] | np.ndarray) -> dict[str, float | int]:
    """Compact deterministic summary statistics with 95% bootstrap CI on mean."""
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
            "mean_ci95_low": 0.0,
            "mean_ci95_high": 0.0,
        }
    ci = _bootstrap_ci_1d(arr, stat="mean")
    return {
        "n": int(arr.size),
        "mean": _safe_float(np.mean(arr)),
        "median": _safe_float(np.median(arr)),
        "std": _safe_float(np.std(arr)),
        "min": _safe_float(np.min(arr)),
        "p25": _safe_float(np.percentile(arr, 25)),
        "p75": _safe_float(np.percentile(arr, 75)),
        "max": _safe_float(np.max(arr)),
        "mean_ci95_low": ci["ci95_low"],
        "mean_ci95_high": ci["ci95_high"],
    }


def summarize_triarm_metric(
    nn_vals: Sequence[float] | np.ndarray,
    na_vals: Sequence[float] | np.ndarray,
    aa_vals: Sequence[float] | np.ndarray,
    *,
    same_cell_vals: Sequence[float] | np.ndarray | None = None,
    chance_level: float | None = None,
) -> dict[str, Any]:
    """Summarize a tri-arm strict ``i != j`` metric with retention CIs and Wilcoxon tests."""
    nn = np.asarray(nn_vals, dtype=np.float64).ravel()
    na = np.asarray(na_vals, dtype=np.float64).ravel()
    aa = np.asarray(aa_vals, dtype=np.float64).ravel()
    if not (nn.shape == na.shape == aa.shape) or nn.size == 0:
        raise ValueError(f"Mismatched tri-arm metric shapes: {nn.shape}, {na.shape}, {aa.shape}")

    ret_raw = _bootstrap_retention_ratio_ci(na, nn, baseline_chance=0.0)
    aa_ret_raw = _bootstrap_retention_ratio_ci(aa, nn, baseline_chance=0.0)

    out: dict[str, Any] = {
        "n_drugs": int(nn.size),
        "named_vs_named_i_neq_j": _summarize_scalar_stats(nn),
        "named_vs_anon_i_neq_j": _summarize_scalar_stats(na),
        "anon_vs_anon_i_neq_j": _summarize_scalar_stats(aa),
        "retention_named_vs_anon_over_named_vs_named": ret_raw,
        "consistency_anon_vs_anon_over_named_vs_named": aa_ret_raw,
        "wilcoxon_named_vs_anon_vs_named_vs_named_two_sided": _safe_wilcoxon(
            na, nn, alternative="two-sided"
        ),
        "wilcoxon_named_vs_anon_less_than_named_vs_named": _safe_wilcoxon(
            na, nn, alternative="less"
        ),
        "wilcoxon_anon_vs_anon_vs_named_vs_named_two_sided": _safe_wilcoxon(
            aa, nn, alternative="two-sided"
        ),
        "wilcoxon_anon_vs_anon_vs_named_vs_anon_two_sided": _safe_wilcoxon(
            aa, na, alternative="two-sided"
        ),
    }
    if chance_level is not None:
        out["above_chance_retention_named_vs_anon"] = _bootstrap_retention_ratio_ci(
            na, nn, baseline_chance=float(chance_level)
        )
        out["above_chance_consistency_anon_vs_anon"] = _bootstrap_retention_ratio_ci(
            aa, nn, baseline_chance=float(chance_level)
        )
    if same_cell_vals is not None:
        out["same_cell_i_eq_j_diagnostic"] = _summarize_scalar_stats(same_cell_vals)
    return out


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
# Lazy-Import Chemical Verification & Asset Loaders (CPU Stage 1 & Stage 5)
# ---------------------------------------------------------------------------


def _compute_desalted_inchikey14(smiles: str) -> str | None:
    """Compute RDKit desalted/uncharged ``InChIKey-14`` (lazy ``rdkit`` import)."""
    if not smiles or not isinstance(smiles, str):
        return None
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        uncharger = rdMolStandardize.Uncharger()
        mol = uncharger.uncharge(chooser.choose(mol))
    except Exception:
        pass
    key = inchi.MolToInchiKey(mol)
    return key[:14].upper() if key and len(key) >= 14 else None


def build_tahoe_and_l1000_exposure_sets(
    *,
    tahoe_drug_metadata_path: Path,
    l1000_compoundinfo_path: Path,
    l1000_mean_cp_catalog_path: Path,
) -> dict[str, Any]:
    """Build RDKit desalted ``InChIKey-14`` and name/BRD sets for Tahoe-100M & L1000."""
    import pyarrow.parquet as pq
    from rdkit import Chem, RDLogger
    from rdkit.Chem import inchi
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    uncharger = rdMolStandardize.Uncharger()

    def _ik14(smi: Any) -> str | None:
        if not isinstance(smi, str) or not smi.strip():
            return None
        m = Chem.MolFromSmiles(smi.strip())
        if m is None:
            return None
        with contextlib.suppress(Exception):
            m = uncharger.uncharge(chooser.choose(m))
        k = inchi.MolToInchiKey(m)
        return k[:14].upper() if k and len(k) >= 14 else None

    for req in (tahoe_drug_metadata_path, l1000_compoundinfo_path, l1000_mean_cp_catalog_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required chemical verification reference missing: {req}")

    # 1. Tahoe-100M drug_metadata.parquet
    tahoe_rows = pq.read_table(tahoe_drug_metadata_path, use_threads=False).to_pylist()
    tahoe_ik14: set[str] = set()
    tahoe_names: set[str] = set()
    for row in tahoe_rows:
        dname = str(row.get("drug") or "").strip().lower()
        if dname:
            tahoe_names.add(dname)
        k = _ik14(row.get("canonical_smiles"))
        if k:
            tahoe_ik14.add(k)

    # 2. L1000 compoundinfo_beta.txt (raw inchi_key[:14] + desalted RDKit when salted/missing)
    l1000_ci_ik14: set[str] = set()
    l1000_ci_names: set[str] = set()
    l1000_ci_brds: set[str] = set()
    with l1000_compoundinfo_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            pid = str(row.get("pert_id") or "").strip().strip('"')
            if pid:
                l1000_ci_brds.add(pid)
            cname = str(row.get("cmap_name") or "").strip().strip('"').lower()
            if cname:
                l1000_ci_names.add(cname)
            aliases_raw = str(row.get("compound_aliases") or "").strip().strip('"')
            if aliases_raw:
                for al in aliases_raw.split("|"):
                    al_c = al.strip().lower()
                    if al_c:
                        l1000_ci_names.add(al_c)
            ik_raw = str(row.get("inchi_key") or "").strip().strip('"')
            if len(ik_raw) >= 14:
                l1000_ci_ik14.add(ik_raw[:14].upper())
            smi_raw = str(row.get("canonical_smiles") or "").strip().strip('"')
            if smi_raw and ("." in smi_raw or len(ik_raw) < 14):
                k = _ik14(smi_raw)
                if k:
                    l1000_ci_ik14.add(k)

    # 3. L1000 l1000_mean_cp_catalog.json.gz
    with gzip.open(l1000_mean_cp_catalog_path, "rt", encoding="utf-8") as gfh:
        l1k_entries = json.load(gfh)
    l1000_cp_names: set[str] = set()
    l1000_cp_brds: set[str] = set()
    for item in l1k_entries:
        if isinstance(item, Sequence) and len(item) >= 3:
            brd = str(item[1]).strip()
            nm = str(item[2]).strip().lower()
            if brd:
                l1000_cp_brds.add(brd)
            if nm:
                l1000_cp_names.add(nm)

    return {
        "tahoe_ik14": tahoe_ik14,
        "tahoe_names": tahoe_names,
        "l1000_ci_ik14": l1000_ci_ik14,
        "l1000_ci_names": l1000_ci_names,
        "l1000_ci_brds": l1000_ci_brds,
        "l1000_cp_names": l1000_cp_names,
        "l1000_cp_brds": l1000_cp_brds,
        "counts": {
            "tahoe_ik14": len(tahoe_ik14),
            "tahoe_names": len(tahoe_names),
            "l1000_compoundinfo_ik14": len(l1000_ci_ik14),
            "l1000_compoundinfo_names": len(l1000_ci_names),
            "l1000_mean_cp_entries": len(l1k_entries),
            "l1000_mean_cp_brds": len(l1000_cp_brds),
        },
    }


def check_drug_exposure_collisions(
    row: Mapping[str, Any],
    exposure_sets: Mapping[str, Any],
    *,
    desalted_ik14: str | None = None,
) -> tuple[str | None, list[str]]:
    """Return ``(desalted_ik14, collision_sources)`` for one catalog drug row."""
    smi = str(row.get("smiles_canonical") or "").strip()
    ik14 = desalted_ik14 if desalted_ik14 is not None else _compute_desalted_inchikey14(smi)
    raw_ik = str(row.get("inchikey") or "").strip().upper()
    raw_ik14 = raw_ik[:14] if len(raw_ik) >= 14 else None

    names_to_check: set[str] = set()
    for field in ("broad_pert_iname", "drug_name", "benchmark_alias"):
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            names_to_check.add(val.strip().lower())
    broad_id = str(row.get("broad_id") or "").strip()

    collisions: list[str] = []
    ik_candidates = {k for k in (ik14, raw_ik14) if k}
    if ik_candidates & exposure_sets["tahoe_ik14"]:
        collisions.append("tahoe_inchikey14")
    if names_to_check & exposure_sets["tahoe_names"]:
        collisions.append("tahoe_name")
    if ik_candidates & exposure_sets["l1000_ci_ik14"]:
        collisions.append("l1000_compoundinfo_inchikey14")
    if names_to_check & exposure_sets["l1000_ci_names"]:
        collisions.append("l1000_compoundinfo_name")
    if broad_id and broad_id in exposure_sets["l1000_ci_brds"]:
        collisions.append("l1000_compoundinfo_brd")
    if names_to_check & exposure_sets["l1000_cp_names"]:
        collisions.append("l1000_mean_cp_name")
    if broad_id and broad_id in exposure_sets["l1000_cp_brds"]:
        collisions.append("l1000_mean_cp_brd")

    return ik14, collisions


def select_unseen_panel_drugs(
    *,
    seed_keys: Sequence[str],
    stratum: str,
    catalog_rows: Sequence[Mapping[str, Any]],
    drug_by_key: Mapping[str, Mapping[str, Any]],
    exposure_sets: Mapping[str, Any],
    used_panel_keys: set[str],
    used_ik14s: set[str],
    target_count: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Verify seed unseen drugs by desalted ``InChIKey-14`` with deterministic fallback."""
    selected: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    def _is_oncology_row(r: Mapping[str, Any]) -> bool:
        area = str(r.get("disease_area") or "").lower()
        return "oncology" in area

    def _is_valid_launched_candidate(r: Mapping[str, Any]) -> bool:
        if str(r.get("clinical_phase") or "").strip().lower() != "launched":
            return False
        if bool(r.get("qc_incompatible", False)):
            return False
        if str(r.get("inclusion_tier") or "").strip().lower() != "core_clinical":
            return False
        smi = str(r.get("smiles_canonical") or "").strip()
        if not smi:
            return False
        if stratum == "intracellular_oncology":
            return _is_oncology_row(r)
        return not _is_oncology_row(r)

    # Pre-sort deterministic fallback pool by lowercased drug_name.
    fallback_pool = sorted(
        (dict(r) for r in catalog_rows if _is_valid_launched_candidate(r)),
        key=lambda r: (
            str(r.get("drug_name") or "").strip().lower(),
            str(r.get("perturbation_id") or ""),
        ),
    )

    def _next_clean_fallback() -> tuple[dict[str, Any], str]:
        for cand in fallback_pool:
            pk = str(cand.get("broad_pert_iname") or cand.get("drug_name") or "").strip().lower()
            if not pk or pk in used_panel_keys:
                continue
            ik14, colls = check_drug_exposure_collisions(cand, exposure_sets)
            if not ik14 or ik14 in used_ik14s or colls:
                continue
            return cand, ik14
        raise RuntimeError(f"Exhausted deterministic fallback pool for unseen stratum {stratum!r}")

    # Pass 1: Verify and reserve all clean seed drugs FIRST so fallback never steals a clean seed.
    slot_results: list[dict[str, Any] | None] = [None] * len(seed_keys)
    slot_prov: list[dict[str, Any] | None] = [None] * len(seed_keys)
    pending_substitutions: list[tuple[int, str, str, str | None, list[str]]] = []

    for idx, seed_key in enumerate(seed_keys):
        norm = seed_key.strip().lower()
        row = drug_by_key.get(norm)
        if row is None:
            pending_substitutions.append(
                (idx, norm, "substituted_missing_from_catalog", None, ["missing_from_catalog"])
            )
            continue

        ik14, collisions = check_drug_exposure_collisions(row, exposure_sets)
        if (
            str(row.get("clinical_phase") or "").strip().lower() == "launched"
            and ik14 is not None
            and not collisions
            and norm not in used_panel_keys
            and ik14 not in used_ik14s
        ):
            used_panel_keys.add(norm)
            used_ik14s.add(ik14)
            slot_results[idx] = {"panel_key": norm, "row": dict(row), "desalted_ik14": ik14}
            slot_prov[idx] = {
                "stratum": stratum,
                "seed_drug": norm,
                "status": "verified_clean_seed",
                "seed_inchikey14": ik14,
                "collision_sources": [],
                "final_drug": norm,
                "final_inchikey14": ik14,
                "final_disease_area": row.get("disease_area"),
                "final_moa": row.get("moa"),
            }
        else:
            reasons = list(collisions)
            if str(row.get("clinical_phase") or "").strip().lower() != "launched":
                reasons.append(f"non_launched_phase:{row.get('clinical_phase')}")
            if ik14 is None:
                reasons.append("rdkit_smiles_parse_failed")
            if ik14 in used_ik14s:
                reasons.append("duplicate_panel_inchikey14")
            pending_substitutions.append(
                (idx, norm, "substituted_collision_fallback", ik14, sorted(set(reasons)))
            )

    # Pass 2: Deterministically substitute any colliding/missing seed slots.
    for idx, norm, status_lbl, seed_ik14, reasons in pending_substitutions:
        fb_row, fb_ik14 = _next_clean_fallback()
        fb_key = str(fb_row.get("broad_pert_iname") or fb_row["drug_name"]).strip().lower()
        used_panel_keys.add(fb_key)
        used_ik14s.add(fb_ik14)
        slot_results[idx] = {"panel_key": fb_key, "row": fb_row, "desalted_ik14": fb_ik14}
        slot_prov[idx] = {
            "stratum": stratum,
            "seed_drug": norm,
            "status": status_lbl,
            "seed_inchikey14": seed_ik14,
            "collision_sources": reasons,
            "final_drug": fb_key,
            "final_inchikey14": fb_ik14,
            "final_disease_area": fb_row.get("disease_area"),
            "final_moa": fb_row.get("moa"),
        }

    selected = [s for s in slot_results if s is not None]
    provenance = [p for p in slot_prov if p is not None]

    if len(selected) != int(target_count):
        raise AssertionError(
            f"Expected {target_count} unseen drugs for {stratum!r}, got {len(selected)}"
        )
    return selected, provenance


def load_cellgemma_tahoe_assets(
    *,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Load CellGemma Tahoe controls, mean_delta_global, and pure-NumPy Tahoe ExpressionDecoder."""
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
    md_path = _resolve("decoders/tahoe/mean_delta_global.json")
    cfg_path = _resolve("decoders/tahoe/config.json")
    wt_path = _resolve("decoders/tahoe/model.safetensors")

    mean_delta_tahoe: dict[str, float] = json.loads(md_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    decoder_tahoe = NumPyExpressionDecoder.from_safetensors(
        wt_path,
        input_dim=int(cfg["input_dim"]),
        hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
    )

    return {
        "controls_path": str(controls_path),
        "tahoe_controls": tahoe_controls,
        "mean_delta_tahoe": mean_delta_tahoe,
        "decoder_tahoe": decoder_tahoe,
        "decoder_weights_bytes": int(wt_path.stat().st_size),
        "decoder_config": cfg,
    }


# ---------------------------------------------------------------------------
# Stage 1: --stage plan (CPU, $0, Zero-Modal)
# ---------------------------------------------------------------------------


def plan_v2_gate_b3(
    *,
    work_dir: Path = DEFAULT_WORK_DIR,
    v2_cache: Path = DEFAULT_V2_CACHE,
    s3c_cache: Path = DEFAULT_S3C_CACHE,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Build 50-drug paired manifest (300 tasks + 4 smoke), RDKit unseen check & SHA-256 parity."""
    import pyarrow.parquet as pq

    from phenocel.inference.prompt_builder import (
        PromptBuilder,
        compute_mean_shift_baseline,
        compute_prompt_sha256,
        format_top_genes,
        wrap_gemma4_turn,
    )
    from phenocel.schemas import PerturbationSpec

    assets = load_cellgemma_tahoe_assets(artifacts_dir=artifacts_dir, offline=offline)
    tahoe_ds = assets["tahoe_controls"]
    mean_delta_tahoe = assets["mean_delta_tahoe"]

    catalog_drugs_path = catalog_dir / "catalog_drugs_v0.1.parquet"
    if not catalog_drugs_path.is_file():
        raise FileNotFoundError(f"Curated drugs catalog not found: {catalog_drugs_path}")

    tahoe_meta_path = v2_cache / "tahoe_meta" / "drug_metadata.parquet"
    l1000_ci_path = s3c_cache / "compoundinfo_beta.txt"
    l1000_cp_path = s3c_cache / "l1000_mean_cp_catalog.json.gz"

    exposure_sets = build_tahoe_and_l1000_exposure_sets(
        tahoe_drug_metadata_path=tahoe_meta_path,
        l1000_compoundinfo_path=l1000_ci_path,
        l1000_mean_cp_catalog_path=l1000_cp_path,
    )

    catalog_rows = pq.read_table(catalog_drugs_path, use_threads=False).to_pylist()
    drug_by_key: dict[str, dict[str, Any]] = {}
    for row in catalog_rows:
        for field in ("broad_pert_iname", "drug_name", "benchmark_alias"):
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                drug_by_key.setdefault(val.strip().lower(), dict(row))

    panel_entries: list[dict[str, Any]] = []
    used_panel_keys: set[str] = set()
    used_ik14s: set[str] = set()

    def _add_seen_drug(key: str, *, domain_stratum: str, sub_stratum: str) -> None:
        norm = key.strip().lower()
        if norm not in drug_by_key:
            raise KeyError(f"Seen panel drug {key!r} not found in {catalog_drugs_path}")
        row = drug_by_key[norm]
        ik14, collisions = check_drug_exposure_collisions(row, exposure_sets)
        if not ik14:
            raise ValueError(f"Failed to compute desalted InChIKey-14 for seen drug {key!r}")
        if norm in used_panel_keys or ik14 in used_ik14s:
            raise ValueError(f"Duplicate drug/InChIKey-14 in seen panel: {key!r} ({ik14})")
        used_panel_keys.add(norm)
        used_ik14s.add(ik14)
        panel_entries.append(
            {
                "panel_key": norm,
                "perturbation_id": str(row["perturbation_id"]),
                "drug_name": str(row["drug_name"]).strip(),
                "smiles": str(row["smiles_canonical"]).strip(),
                "desalted_inchikey14": ik14,
                "domain_stratum": domain_stratum,
                "sub_stratum": sub_stratum,
                "exposure_group": "seen_in_tahoe",
                "exposure_collisions": collisions,
                "moa": None if row.get("moa") is None else str(row["moa"]).strip(),
                "clinical_phase": (
                    None
                    if row.get("clinical_phase") is None
                    else str(row["clinical_phase"]).strip()
                ),
                "disease_area": (
                    None if row.get("disease_area") is None else str(row["disease_area"]).strip()
                ),
            }
        )

    for dk in SEEN_ONCOLOGY_DRUGS:
        _add_seen_drug(
            dk, domain_stratum="intracellular_oncology", sub_stratum="intracellular_oncology"
        )
    for dk in SEEN_REST_NEURO_CARDIO_DRUGS:
        _add_seen_drug(dk, domain_stratum="rest", sub_stratum="neuro_cardiovascular")
    for dk in SEEN_REST_ANTI_INFECTIVE_OTHER_DRUGS:
        _add_seen_drug(dk, domain_stratum="rest", sub_stratum="anti_infective_other")

    unseen_onc, prov_onc = select_unseen_panel_drugs(
        seed_keys=UNSEEN_ONCOLOGY_SEED_DRUGS,
        stratum="intracellular_oncology",
        catalog_rows=catalog_rows,
        drug_by_key=drug_by_key,
        exposure_sets=exposure_sets,
        used_panel_keys=used_panel_keys,
        used_ik14s=used_ik14s,
        target_count=5,
    )
    unseen_rest, prov_rest = select_unseen_panel_drugs(
        seed_keys=UNSEEN_REST_SEED_DRUGS,
        stratum="rest",
        catalog_rows=catalog_rows,
        drug_by_key=drug_by_key,
        exposure_sets=exposure_sets,
        used_panel_keys=used_panel_keys,
        used_ik14s=used_ik14s,
        target_count=5,
    )

    for stratum_lbl, sel_list in (
        ("intracellular_oncology", unseen_onc),
        ("rest", unseen_rest),
    ):
        for item in sel_list:
            row = item["row"]
            panel_entries.append(
                {
                    "panel_key": item["panel_key"],
                    "perturbation_id": str(row["perturbation_id"]),
                    "drug_name": str(row["drug_name"]).strip(),
                    "smiles": str(row["smiles_canonical"]).strip(),
                    "desalted_inchikey14": item["desalted_ik14"],
                    "domain_stratum": stratum_lbl,
                    "sub_stratum": f"unseen_{stratum_lbl}",
                    "exposure_group": "unseen_in_tahoe_and_l1000",
                    "exposure_collisions": [],
                    "moa": None if row.get("moa") is None else str(row["moa"]).strip(),
                    "clinical_phase": (
                        None
                        if row.get("clinical_phase") is None
                        else str(row["clinical_phase"]).strip()
                    ),
                    "disease_area": (
                        None
                        if row.get("disease_area") is None
                        else str(row["disease_area"]).strip()
                    ),
                }
            )

    if len(panel_entries) != 50:
        raise AssertionError(f"Expected 50 panel drugs, got {len(panel_entries)}")

    # Build Tahoe native cell templates for cell_idx = 0, 1, 2.
    cell_templates: dict[str, dict[str, str]] = {}
    ctrl_base_by_template: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tahoe_genes = tuple(tahoe_ds.genes)
    for c_idx in CELL_INDICES:
        t_ctrl = tahoe_ds.expression_matrix[c_idx]
        t_base = compute_mean_shift_baseline(t_ctrl, tahoe_genes, mean_delta_tahoe)
        t_key = f"tahoe_native_{c_idx}"
        cell_templates[t_key] = {
            "source_genes": format_top_genes(t_ctrl, tahoe_genes, k=1000),
            "baseline_genes": format_top_genes(t_base, tahoe_genes, k=1000),
        }
        ctrl_base_by_template[t_key] = (t_ctrl, t_base)

    templates_payload: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "preamble": PREAMBLE,
        "cell_indices": list(CELL_INDICES),
        "cell_templates": cell_templates,
        "gene_vocabs": {"tahoe": " ".join(tahoe_genes)},
    }

    pb = PromptBuilder(kg_sentences={})
    tasks: list[dict[str, Any]] = []
    n_verified_pb = 0
    n_verified_wrap = 0
    max_prompt_words = 0

    for entry in panel_entries:
        for rep_idx, c_idx in enumerate(CELL_INDICES):
            t_key = f"tahoe_native_{c_idx}"
            ctrl_arr, base_arr = ctrl_base_by_template[t_key]
            tpl = cell_templates[t_key]

            branch_shas: dict[str, str] = {}
            for branch_name, prompt_drug_name in (
                (BRANCH_NAMED, entry["drug_name"]),
                (BRANCH_ANON, ANON_DRUG_NAME),
            ):
                spec = PerturbationSpec(
                    modality="small_molecule",
                    context_id="tahoe_solid",
                    decoder_name="tahoe",
                    drug_name=prompt_drug_name,
                    smiles=entry["smiles"],
                    concentration_um=CONCENTRATION_UM,
                )
                pb_prompt, pb_sha = pb.build_with_hash(spec, tahoe_genes, ctrl_arr, base_arr)

                pert_text = (
                    f"Drug name: {prompt_drug_name}\n"
                    f"Drug SMILES: {entry['smiles']}\n"
                    f"Concentration: {format_concentration_um_pure(CONCENTRATION_UM)}"
                )
                body = (
                    f"{PREAMBLE}\n\n"
                    f"{pert_text}\n\n"
                    f"Source: {tpl['source_genes']}\n\n"
                    f"Mean Global prediction: {tpl['baseline_genes']}\n"
                    "Target: "
                )
                wrap_prompt = wrap_gemma4_turn(body)
                wrap_sha = compute_prompt_sha256(wrap_prompt)
                if wrap_prompt != pb_prompt or wrap_sha != pb_sha:
                    raise AssertionError(
                        f"PromptBuilder vs wrap_gemma4_turn mismatch for "
                        f"{entry['panel_key']} ({branch_name}, r{rep_idx})"
                    )
                n_verified_wrap += 1

                task_id = f"b3|{branch_name}|{entry['panel_key']}|r{rep_idx}"
                task: dict[str, Any] = {
                    "task_id": task_id,
                    "gate": "v2_gate_b3",
                    "branch": branch_name,
                    "panel_key": entry["panel_key"],
                    "perturbation_id": entry["perturbation_id"],
                    "drug_name": entry["drug_name"],
                    "prompt_drug_name": prompt_drug_name,
                    "smiles": entry["smiles"],
                    "desalted_inchikey14": entry["desalted_inchikey14"],
                    "concentration_um": CONCENTRATION_UM,
                    "concentration_label": format_concentration_um_pure(CONCENTRATION_UM),
                    "domain_stratum": entry["domain_stratum"],
                    "sub_stratum": entry["sub_stratum"],
                    "exposure_group": entry["exposure_group"],
                    "moa": entry["moa"],
                    "clinical_phase": entry["clinical_phase"],
                    "disease_area": entry["disease_area"],
                    "modality": "small_molecule",
                    "decoder_name": "tahoe",
                    "repeat_idx": int(rep_idx),
                    "cell_idx": int(c_idx),
                    "template_key": t_key,
                    "template_group": t_key,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "prompt_sha256": pb_sha,
                    "seed": compute_task_seed(task_id, pb_sha),
                }
                reconstructed = reconstruct_turn_prompt(task, templates_payload, verify_sha256=True)
                if reconstructed != pb_prompt:
                    raise AssertionError(f"1:1 PromptBuilder parity failed for {task_id!r}")
                n_verified_pb += 1
                branch_shas[branch_name] = pb_sha
                w_cnt = len(pb_prompt.split())
                if w_cnt > max_prompt_words:
                    max_prompt_words = w_cnt
                tasks.append(task)

            if branch_shas[BRANCH_NAMED] == branch_shas[BRANCH_ANON]:
                raise AssertionError(
                    f"Named and COMPOUND_001 prompts collided for {entry['panel_key']}"
                )

    if len(tasks) != 300 or n_verified_pb != 300 or n_verified_wrap != 300:
        raise AssertionError(
            "Expected 300 verified tasks "
            f"(got len={len(tasks)}, pb={n_verified_pb}, wrap={n_verified_wrap})"
        )
    if len({t["task_id"] for t in tasks}) != 300:
        raise AssertionError("Duplicate task_id in V2-Gate-B3 manifest")
    if len({t["prompt_sha256"] for t in tasks}) != 300:
        raise AssertionError("Duplicate prompt_sha256 in V2-Gate-B3 manifest")

    # Sort deterministically by (template_group, task_id) to maximize vLLM prefix caching.
    tasks.sort(key=lambda t: (str(t["template_group"]), str(t["task_id"])))
    task_by_id = {str(t["task_id"]): t for t in tasks}

    # Build 4-task smoke panel: 2 drugs x 2 branches (repeat_idx=0, cell_idx=0).
    smoke_tasks: list[dict[str, Any]] = []
    for dk in SMOKE_DRUG_KEYS:
        for br in (BRANCH_NAMED, BRANCH_ANON):
            tid = f"b3|{br}|{dk}|r0"
            if tid not in task_by_id:
                raise KeyError(f"Smoke task {tid!r} missing from manifest")
            st = dict(task_by_id[tid])
            st["smoke_label"] = f"{dk}_{br}"
            reconstruct_turn_prompt(st, templates_payload, verify_sha256=True)
            smoke_tasks.append(st)

    manifests_dir = work_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    counts_by_domain = {
        "intracellular_oncology": sum(
            1 for e in panel_entries if e["domain_stratum"] == "intracellular_oncology"
        ),
        "rest": sum(1 for e in panel_entries if e["domain_stratum"] == "rest"),
    }
    counts_by_exposure = {
        "seen_in_tahoe": sum(1 for e in panel_entries if e["exposure_group"] == "seen_in_tahoe"),
        "unseen_in_tahoe_and_l1000": sum(
            1 for e in panel_entries if e["exposure_group"] == "unseen_in_tahoe_and_l1000"
        ),
    }

    unseen_provenance = prov_onc + prov_rest
    manifest_payload = {
        "schema_version": "phenocel_v2_gate_b3_manifest_v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "serving_engine": SERVING_ENGINE,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "concentration_um": CONCENTRATION_UM,
        "anon_drug_name": ANON_DRUG_NAME,
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_repeats": N_REPEATS,
        "sampling": {
            "temperature": SAMPLING_TEMPERATURE,
            "top_p": SAMPLING_TOP_P,
            "top_k": SAMPLING_TOP_K,
        },
        "n_drugs": len(panel_entries),
        "n_tasks": len(tasks),
        "counts_by_domain": counts_by_domain,
        "counts_by_exposure": counts_by_exposure,
        "chemical_verification_counts": exposure_sets["counts"],
        "unseen_selection_provenance": unseen_provenance,
        "panel_drugs": panel_entries,
        "tasks": tasks,
    }
    smoke_payload = {
        "schema_version": "phenocel_v2_gate_b3_smoke_v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "max_model_len": MAX_MODEL_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "n_tasks": len(smoke_tasks),
        "tasks": smoke_tasks,
    }

    templates_path = manifests_dir / "templates.json"
    manifest_path = manifests_dir / "manifest.json"
    smoke_path = manifests_dir / "smoke_tasks.json"

    templates_path.write_text(
        json.dumps(templates_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
        newline="\n",
    )
    write_json_strict(manifest_path, manifest_payload)
    write_json_strict(smoke_path, smoke_payload)

    plan_summary = sanitize_json_payload(
        _sanitize_portable_paths_recursive(
            {
                "schema_version": "phenocel_v2_gate_b3_plan_summary_v1",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "serving_engine": SERVING_ENGINE,
                "offline": bool(offline),
                "n_drugs": len(panel_entries),
                "n_tasks_total": len(tasks),
                "n_smoke_tasks": len(smoke_tasks),
                "counts_by_domain": counts_by_domain,
                "counts_by_exposure": counts_by_exposure,
                "sha256_parity_audit": {
                    "prompt_builder_verified": int(n_verified_pb),
                    "wrap_gemma4_turn_verified": int(n_verified_wrap),
                    "all_passed": bool(n_verified_pb == 300 and n_verified_wrap == 300),
                    "unique_task_ids": len({t["task_id"] for t in tasks}),
                    "unique_prompt_sha256": len({t["prompt_sha256"] for t in tasks}),
                },
                "max_prompt_words_approx": int(max_prompt_words),
                "chemical_verification_counts": exposure_sets["counts"],
                "unseen_selection_provenance": unseen_provenance,
                "unseen_final_drugs": [
                    {
                        "panel_key": e["panel_key"],
                        "domain_stratum": e["domain_stratum"],
                        "desalted_inchikey14": e["desalted_inchikey14"],
                        "clinical_phase": e["clinical_phase"],
                        "disease_area": e["disease_area"],
                    }
                    for e in panel_entries
                    if e["exposure_group"] == "unseen_in_tahoe_and_l1000"
                ],
                "smoke_task_ids": [
                    {"smoke_label": str(st["smoke_label"]), "task_id": str(st["task_id"])}
                    for st in smoke_tasks
                ],
                "files": {
                    "templates_json": _portable_path_str(templates_path),
                    "templates_bytes": int(templates_path.stat().st_size),
                    "manifest_json": _portable_path_str(manifest_path),
                    "manifest_bytes": int(manifest_path.stat().st_size),
                    "smoke_tasks_json": _portable_path_str(smoke_path),
                    "smoke_tasks_bytes": int(smoke_path.stat().st_size),
                },
            }
        )
    )
    write_json_strict(manifests_dir / "plan_summary.json", plan_summary)
    write_json_strict(work_dir / "plan_summary.json", plan_summary)
    return dict(plan_summary)


# ---------------------------------------------------------------------------
# Stage 2/3 Helpers: Smoke Audit & Cumulative Budget Cap (Adjustment #1)
# ---------------------------------------------------------------------------


def evaluate_smoke_outputs(
    *,
    smoke_tasks: Sequence[Mapping[str, Any]],
    smoke_records: Sequence[Mapping[str, Any]],
    templates: Mapping[str, Any],
    worker_metrics: Mapping[str, Any],
    n_run_tasks: int = 300,
    checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
    max_num_seqs: int = 128,
    gpu: str = DEFAULT_GPU,
    max_budget_usd: float = DEFAULT_MAX_BUDGET_USD,
) -> dict[str, Any]:
    """Audit all 4 smoke outputs on CPU and project cumulative ``smoke + run`` spend."""
    tahoe_vocab = frozenset(get_tahoe_vocab_from_templates(templates))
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
                {"smoke_label": smoke_label, "task_id": tid, "passed": False, "error": "missing"}
            )
            continue

        err = rec.get("error")
        raw_text = str(rec.get("raw_text") or "")
        up, down, st = parse_and_dedup_stage1(raw_text, tahoe_vocab)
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
            task_failures.append(f"context_overflow: {p_tok} + {MAX_NEW_TOKENS} > {MAX_MODEL_LEN}")
        if task_failures:
            gate_failures.append(f"{smoke_label}: " + "; ".join(task_failures))

        per_task_audit.append(
            {
                "smoke_label": smoke_label,
                "task_id": tid,
                "branch": str(task["branch"]),
                "panel_key": str(task["panel_key"]),
                "prompt_drug_name": str(task["prompt_drug_name"]),
                "prompt_token_count": p_tok,
                "generated_token_count": g_tok,
                "finish_reason": str(rec.get("finish_reason") or ""),
                "n_total_word_tokens": int(st["n_total_tokens"]),
                "n_unique_up": len(up),
                "n_unique_down": len(down),
                "syntax_valid_rate": (float(fv) / float(ft)) if ft > 0 else 0.0,
                "vocab_valid_rate": (float(st["n_vocab_valid"]) / float(ft) if ft > 0 else 0.0),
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
    max_prompt_tokens = (
        max(prompt_lengths) if prompt_lengths else int(worker_metrics.get("max_prompt_tokens", 0))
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
    mean_gen_toks = float(np.mean(gen_lengths)) if gen_lengths else 2000.0

    # Ground batch-100 projection in V2-G2 empirical L40S throughput (1478 tok/s) when healthy
    # (small 4-task smoke includes a one-time Triton JIT spike), while clamping 2-drug smoke token
    # length against the empirical V2-G2 0.5 uM 40-drug mean (2101 tok/task).
    eff_batch = min(int(checkpoint_tasks), int(max_num_seqs))
    roofline_est = max(
        smoke_tok_per_s, smoke_per_seq_tok_s * float(eff_batch) * ROOFLINE_BATCH_EFFICIENCY
    )
    if gpu == DEFAULT_GPU and smoke_tok_per_s >= 100.0:
        projected_batch_tok_s = max(
            V2G2_VERIFIED_L40S_TOK_S, min(S2B_VERIFIED_L40S_TOK_S, roofline_est)
        )
    else:
        projected_batch_tok_s = min(V2G2_VERIFIED_L40S_TOK_S, roofline_est)

    est_mean_toks = min(2200.0, max(V2G2_EMPIRICAL_0_5_UM_MEAN_TOKENS, min(mean_gen_toks, 2200.0)))
    projected_run_tokens = float(n_run_tasks) * est_mean_toks
    projected_run_gen_s = (
        projected_run_tokens / projected_batch_tok_s if projected_batch_tok_s > 0.0 else 0.0
    )
    projected_run_gpu_s_raw = model_load_s + projected_run_gen_s
    projected_run_gpu_s_margin = model_load_s + (projected_run_gen_s * BUDGET_SAFETY_MARGIN)
    projected_run_usd_raw = (projected_run_gpu_s_raw / 3600.0) * hourly_usd
    projected_run_usd_with_margin = (projected_run_gpu_s_margin / 3600.0) * hourly_usd
    remaining_budget_usd = max(0.0, float(max_budget_usd) - smoke_gross_usd)
    projected_total_usd_with_margin = smoke_gross_usd + projected_run_usd_with_margin

    smoke_passed = len(gate_failures) == 0 and len(per_task_audit) == len(smoke_tasks)
    within_budget = projected_total_usd_with_margin <= float(max_budget_usd)

    return dict(
        sanitize_json_payload(
            {
                "schema_version": "phenocel_v2_gate_b3_smoke_results_v1",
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
                    "estimated_mean_tokens_per_task": float(est_mean_toks),
                    "projected_run_tokens": float(projected_run_tokens),
                    "projected_batch_tokens_per_s": float(projected_batch_tok_s),
                    "roofline_batch_efficiency": float(ROOFLINE_BATCH_EFFICIENCY),
                    "safety_margin_multiplier": float(BUDGET_SAFETY_MARGIN),
                    "projected_run_gpu_seconds_raw": float(projected_run_gpu_s_raw),
                    "projected_run_usd_raw": float(projected_run_usd_raw),
                    "projected_run_usd_with_margin": float(projected_run_usd_with_margin),
                    "smoke_gross_usd": float(smoke_gross_usd),
                    "remaining_budget_usd": float(remaining_budget_usd),
                    "projected_total_usd_with_margin": float(projected_total_usd_with_margin),
                    "max_budget_usd": float(max_budget_usd),
                    "within_budget": bool(within_budget),
                },
                "per_task_audit": per_task_audit,
            }
        )
    )


def validate_preflight_cumulative_budget(
    smoke_data: Mapping[str, Any],
    max_budget_usd: float,
    *,
    gpu: str = DEFAULT_GPU,
    teardown_reserve_usd: float = TEARDOWN_BUDGET_RESERVE_USD,
    prior_run_gross_usd: float = 0.0,
) -> dict[str, Any]:
    """Architect Adjustment #1: Enforce cumulative ``smoke + prior_run + run <= cap``."""
    if not bool(smoke_data.get("smoke_passed")):
        raise RuntimeError(
            f"Pre-flight abort: smoke_passed is False ({smoke_data.get('gate_failures')})"
        )
    cap_usd = float(max_budget_usd)
    if cap_usd <= 0.0 or not math.isfinite(cap_usd):
        raise BudgetLimitAbortError(f"Invalid max_budget_usd={cap_usd!r}")

    smoke_usd = float(smoke_data.get("smoke_gross_usd", 0.0))
    if not math.isfinite(smoke_usd) or smoke_usd < 0.0:
        raise BudgetLimitAbortError(f"Invalid smoke_gross_usd={smoke_usd!r} in smoke_results.json")

    prior_usd = float(prior_run_gross_usd)
    if not math.isfinite(prior_usd) or prior_usd < 0.0:
        raise BudgetLimitAbortError(f"Invalid prior_run_gross_usd={prior_usd!r}")

    prior_total_usd = smoke_usd + prior_usd
    remaining_budget_usd = cap_usd - prior_total_usd
    if remaining_budget_usd <= float(teardown_reserve_usd):
        raise BudgetLimitAbortError(
            f"Pre-flight cumulative budget abort: smoke (${smoke_usd:.4f}) + prior_run "
            f"(${prior_usd:.4f}) = ${prior_total_usd:.4f} leaves only "
            f"${remaining_budget_usd:.4f} <= teardown reserve ${teardown_reserve_usd:.2f} "
            f"under --max-budget-usd ${cap_usd:.2f}"
        )

    cp = smoke_data.get("cost_projection") or {}
    proj_run_usd = float(cp.get("projected_run_usd_with_margin", 0.0))
    proj_total_usd = prior_total_usd + proj_run_usd
    if proj_total_usd > cap_usd:
        raise BudgetLimitAbortError(
            f"Pre-flight cumulative budget abort: smoke (${smoke_usd:.4f}) + prior_run "
            f"(${prior_usd:.4f}) + projected run (${proj_run_usd:.4f}) = ${proj_total_usd:.4f} "
            f"> --max-budget-usd ${cap_usd:.2f} (remaining_budget_usd=${remaining_budget_usd:.4f})"
        )

    hourly_usd = float(GPU_HOURLY_USD.get(gpu, L40S_HOURLY_USD))
    effective_run_budget_usd = max(0.0, remaining_budget_usd - float(teardown_reserve_usd))
    max_run_gpu_sec = int((effective_run_budget_usd / hourly_usd) * 3600.0)
    if max_run_gpu_sec < 60:
        raise BudgetLimitAbortError(
            f"Pre-flight cumulative budget abort: effective remaining budget "
            f"${effective_run_budget_usd:.4f} yields only {max_run_gpu_sec}s GPU (< 60s)"
        )

    return {
        "max_budget_usd": cap_usd,
        "smoke_gross_usd": smoke_usd,
        "prior_run_gross_usd": prior_usd,
        "prior_total_spent_usd": prior_total_usd,
        "remaining_budget_usd": remaining_budget_usd,
        "effective_run_budget_usd": effective_run_budget_usd,
        "proj_run_usd": proj_run_usd,
        "proj_total_usd": proj_total_usd,
        "hourly_usd": hourly_usd,
        "max_run_gpu_sec": max_run_gpu_sec,
    }


def compute_pre_restart_billing_audit(run_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Compute transparent pre-restart GPU billing audit when ``skipped_resumed > 0``."""
    worker_res = run_summary.get("worker_result") or {}
    completed = int(worker_res.get("completed_this_run") or 0)
    skipped = int(worker_res.get("skipped_resumed") or 0)
    hourly_usd = float(run_summary.get("gpu_hourly_usd") or L40S_HOURLY_USD)
    max_budget_usd = float(run_summary.get("max_budget_usd") or DEFAULT_MAX_BUDGET_USD)
    smoke_usd = float(run_summary.get("smoke_gross_usd") or 0.0)
    run_usd = float(run_summary.get("run_gross_usd") or 0.0)
    combined_gpu_s = float(run_summary.get("combined_gpu_seconds") or 0.0)
    combined_usd = float(run_summary.get("combined_gross_usd") or 0.0)
    recorded_prior_usd = float(run_summary.get("prior_run_gross_usd") or 0.0)

    if skipped > 0:
        if recorded_prior_usd > 0.0:
            pre_restart_usd = recorded_prior_usd
            pre_restart_gpu_s = (pre_restart_usd / hourly_usd) * 3600.0
            est_method = "recorded_prior_run_gross_usd"
            est_total_gpu_s = combined_gpu_s
            est_total_usd = combined_usd
        else:
            model_load_s = float(worker_res.get("model_load_time_s") or 0.0)
            method_wall_s = float(worker_res.get("method_wall_time_s") or 0.0)
            prorated_gen_s = (method_wall_s * (skipped / completed)) if completed > 0 else 0.0
            pre_restart_gpu_s = model_load_s + prorated_gen_s
            pre_restart_usd = (pre_restart_gpu_s / 3600.0) * hourly_usd
            est_method = "prorated_single_container_load_plus_per_task_wall_time"
            est_total_gpu_s = combined_gpu_s + pre_restart_gpu_s
            est_total_usd = combined_usd + pre_restart_usd
        billing_note = (
            f"Resumed run completed {completed} tasks and skipped {skipped} tasks already "
            f"checkpointed by an interrupted pre-restart Modal container. combined_gross_usd "
            f"(${combined_usd:.4f}) reflects smoke (${smoke_usd:.4f}) + resumed chunk "
            f"(${run_usd:.4f}); accounting for the pre-restart chunk (${pre_restart_usd:.4f} "
            f"for {skipped} tasks across {pre_restart_gpu_s:.1f}s) yields "
            f"estimated_total_billed_gross_usd=${est_total_usd:.4f} <= ${max_budget_usd:.2f}."
        )
    else:
        pre_restart_gpu_s = 0.0
        pre_restart_usd = 0.0
        est_method = "none_no_resumed_tasks"
        est_total_gpu_s = combined_gpu_s
        est_total_usd = combined_usd
        billing_note = (
            "Single uninterrupted run (0 resumed tasks); combined_gross_usd equals total "
            "billed spend."
        )

    return {
        "worker_completed_this_run": completed,
        "worker_skipped_resumed": skipped,
        "pre_restart_resumed_tasks": skipped,
        "pre_restart_estimation_method": est_method,
        "pre_restart_estimated_gpu_seconds": float(pre_restart_gpu_s),
        "pre_restart_estimated_gross_usd": float(pre_restart_usd),
        "estimated_total_billed_gpu_seconds": float(est_total_gpu_s),
        "estimated_total_billed_gross_usd": float(est_total_usd),
        "estimated_total_within_budget": bool(est_total_usd <= max_budget_usd),
        "billing_note": billing_note,
    }


# ---------------------------------------------------------------------------
# Stage 5: --stage analyze (100% CPU, --offline, Zero-Modal, Zero-PyTorch)
# ---------------------------------------------------------------------------


def _reconstruct_branch_profiles(
    *,
    manifest: Mapping[str, Any],
    output_records: Sequence[Mapping[str, Any]],
    assets: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconstruct Stage 1 + pure-NumPy Stage 2 profiles for ``named`` and ``anon`` branches."""
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    tahoe_ds = assets["tahoe_controls"]
    tahoe_genes = tuple(str(g).strip().upper() for g in tahoe_ds.genes)
    tahoe_vocab_set = frozenset(tahoe_genes)
    decoder = assets["decoder_tahoe"]
    mean_delta = assets["mean_delta_tahoe"]

    ctrl_base_by_cell: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c_idx in CELL_INDICES:
        ctrl = tahoe_ds.expression_matrix[c_idx]
        base = compute_mean_shift_baseline(ctrl, tahoe_genes, mean_delta)
        ctrl_base_by_cell[c_idx] = (ctrl, base)

    rec_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    n_errors = 0
    for rec in output_records:
        if rec.get("error") is not None:
            n_errors += 1
            continue
        rec_by_key[(str(rec["task_id"]), str(rec["prompt_sha256"]))] = rec

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for task in manifest["tasks"]:
        grouped.setdefault((str(task["branch"]), str(task["panel_key"])), []).append(task)

    profiles: dict[str, dict[str, dict[str, Any]]] = {BRANCH_NAMED: {}, BRANCH_ANON: {}}
    n_matched = 0
    tot_gen_tokens = 0
    tot_word_tokens = 0
    tot_syntax_valid = 0
    tot_vocab_valid = 0
    n_negative_clamped = 0

    for (branch, panel_key), group in sorted(grouped.items()):
        group_sorted = sorted(group, key=lambda t: int(t["repeat_idx"]))
        rep_lists: list[tuple[list[str], list[str]]] = []
        rep_weights: list[dict[str, float]] = []
        rep_ranked_tokens: list[list[str]] = []
        rep_gen_tokens: list[int] = []
        rep_word_tokens: list[int] = []
        rep_n_unique_degs: list[int] = []
        rep_n_up: list[int] = []
        rep_n_down: list[int] = []
        rep_res_list: list[np.ndarray] = []
        rep_lfc_list: list[np.ndarray] = []
        rep_l2_norms: list[float] = []

        for task in group_sorted:
            key = (str(task["task_id"]), str(task["prompt_sha256"]))
            if key not in rec_by_key:
                raise RuntimeError(f"Missing completed GPU record for task_id={task['task_id']!r}")
            rec = rec_by_key[key]
            n_matched += 1

            raw_text = str(rec.get("raw_text") or "")
            gen_toks = int(rec.get("generated_token_count", 0))
            tot_gen_tokens += gen_toks

            up, down, st = parse_and_dedup_stage1(raw_text, tahoe_vocab_set)
            tot_word_tokens += int(st["n_total_tokens"])
            tot_syntax_valid += int(st["n_syntax_valid"])
            tot_vocab_valid += int(st["n_vocab_valid"])

            w_rep = compute_stage1_reciprocal_weights(up, down)
            ranked_rep = consensus_to_ranked_signed_tokens(w_rep)

            c_idx = int(task["cell_idx"])
            ctrl_expr, baseline = ctrl_base_by_cell[c_idx]
            pred_raw, _ = decoder.reconstruct((up, down), tahoe_genes, ctrl_expr, baseline)
            if bool(np.any(pred_raw < 0.0)):
                n_negative_clamped += int(np.sum(pred_raw < 0.0))
            pred_expr = np.maximum(np.float32(0.0), pred_raw)
            res_delta = pred_expr.astype(np.float64) - baseline.astype(np.float64)
            pred_lfc = pred_expr.astype(np.float64) - ctrl_expr.astype(np.float64)

            rep_lists.append((up, down))
            rep_weights.append(w_rep)
            rep_ranked_tokens.append(ranked_rep)
            rep_gen_tokens.append(gen_toks)
            rep_word_tokens.append(int(st["n_total_tokens"]))
            rep_n_unique_degs.append(len(up) + len(down))
            rep_n_up.append(len(up))
            rep_n_down.append(len(down))
            rep_res_list.append(res_delta)
            rep_lfc_list.append(pred_lfc)
            rep_l2_norms.append(float(np.linalg.norm(res_delta)))

        w_bar, pi = aggregate_stage1_consensus(rep_lists)
        ranked_signed = consensus_to_ranked_signed_tokens(w_bar)
        rep_res_arr = np.stack(rep_res_list, axis=0)
        rep_lfc_arr = np.stack(rep_lfc_list, axis=0)
        mean_res = np.mean(rep_res_arr, axis=0)
        mean_lfc = np.mean(rep_lfc_arr, axis=0)

        profiles[branch][panel_key] = {
            "branch": branch,
            "panel_key": panel_key,
            "task_meta": dict(group_sorted[0]),
            "n_repeats": len(group_sorted),
            "w_bar": w_bar,
            "pi": pi,
            "ranked_signed": ranked_signed,
            "w_bar_l2_norm": w_bar_l2_norm(w_bar),
            "rep_weights": rep_weights,
            "rep_ranked_tokens": rep_ranked_tokens,
            "rep_generated_tokens": rep_gen_tokens,
            "mean_generated_tokens": float(np.mean(rep_gen_tokens)),
            "rep_word_tokens": rep_word_tokens,
            "mean_word_tokens": float(np.mean(rep_word_tokens)),
            "rep_n_unique_degs": rep_n_unique_degs,
            "mean_n_unique_degs": float(np.mean(rep_n_unique_degs)),
            "mean_n_up": float(np.mean(rep_n_up)),
            "mean_n_down": float(np.mean(rep_n_down)),
            "rep_residual_deltas": rep_res_arr,
            "rep_predicted_lfcs": rep_lfc_arr,
            "mean_residual_delta": mean_res,
            "mean_predicted_lfc": mean_lfc,
            "stage2_l2_norm_mean_profile": float(np.linalg.norm(mean_res)),
            "stage2_l2_norm_mean_rep": float(np.mean(rep_l2_norms)),
            "rep_stage2_l2_norms": rep_l2_norms,
        }

    return {
        "profiles": profiles,
        "tahoe_genes": tahoe_genes,
        "audit": {
            "n_manifest_tasks": len(manifest["tasks"]),
            "n_tasks_matched": int(n_matched),
            "n_error_records_ignored": int(n_errors),
            "total_generated_tokens": int(tot_gen_tokens),
            "total_word_tokens_parsed": int(tot_word_tokens),
            "syntax_valid_rate": (
                float(tot_syntax_valid / tot_word_tokens) if tot_word_tokens > 0 else 0.0
            ),
            "vocab_valid_rate": (
                float(tot_vocab_valid / tot_word_tokens) if tot_word_tokens > 0 else 0.0
            ),
            "stage2_negative_ulp_entries_clamped_to_zero": int(n_negative_clamped),
            "decoder_weights_bytes": int(assets["decoder_weights_bytes"]),
        },
    }


def _load_frozen_szalai_anchors(indices_root: Path) -> dict[str, dict[str, Any]]:
    """Compute frozen v0.1 ``tahoe_solid`` Szalai anchors (lazy imports)."""
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_v2_gates_cpu as v2cpu

    from phenocel.index import ContextIndex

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
    return {
        ax: {
            "ref_median": float(frozen_axes[ax]["ref_median"]),
            "ref_mad": float(frozen_axes[ax]["ref_mad"]),
            "ref_scale": float(frozen_axes[ax]["ref_scale"]),
            "ref_modality": str(frozen_axes[ax]["ref_modality"]),
            "ref_n_drugs": int(frozen_axes[ax]["ref_n_drugs"]),
        }
        for ax in ("szalai_combined", "acute_stress_z", "prolif_arrest_z")
    }


def evaluate_cohort_ablation_metrics(
    *,
    drug_keys: Sequence[str],
    named_profiles: Mapping[str, Mapping[str, Any]],
    anon_profiles: Mapping[str, Mapping[str, Any]],
    szalai_named: Mapping[str, Mapping[str, Mapping[str, float]]],
    szalai_anon: Mapping[str, Mapping[str, Mapping[str, float]]],
    per_drug_metrics: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute strict ``i != j`` tri-arm metrics, PDS, and magnitude/Szalai shifts for a cohort."""
    keys = list(drug_keys)
    k = len(keys)
    if k < 2:
        raise ValueError(f"Cohort requires >= 2 drugs (got {k})")

    # 1. Intra-stratum PDS_cos(residual_delta) strictly under i != j.
    named_res_tensor = np.stack([named_profiles[dk]["rep_residual_deltas"] for dk in keys], axis=0)
    anon_res_tensor = np.stack([anon_profiles[dk]["rep_residual_deltas"] for dk in keys], axis=0)
    pds_tri = compute_strict_i_neq_j_pds_triarm(named_res_tensor, anon_res_tensor, metric="cosine")
    pds_summary = summarize_triarm_metric(
        pds_tri["named_vs_named_per_drug"],
        pds_tri["named_vs_anon_per_drug"],
        pds_tri["anon_vs_anon_per_drug"],
        same_cell_vals=pds_tri["same_cell_i_eq_j_per_drug_diagnostic"],
        chance_level=0.5,
    )
    pds_summary["pairwise_auroc"] = pds_tri["pairwise_auroc"]
    pds_summary["top1_accuracy"] = pds_tri["top1_accuracy"]
    pds_summary["consensus_3rep_mean_pds_diagnostic"] = pds_tri[
        "consensus_3rep_mean_pds_diagnostic"
    ]

    # 2. Per-drug strict i != j metrics aggregated over cohort.
    metric_names = (
        "des_sign_concordance_top100",
        "des_sign_concordance_top150",
        "des_nonzero_pred_sign_concordance_top100",
        "des_signed_top100_deg_jaccard",
        "delta_spearman_residual_delta",
        "delta_spearman_predicted_lfc",
        "residual_delta_cosine",
        "top50_rbo_09",
        "top50_jaccard",
        "w_bar_cosine",
    )
    triarm_summaries: dict[str, Any] = {"pds_cos_residual_delta": pds_summary}
    for m_name in metric_names:
        nn = [float(per_drug_metrics[dk][m_name]["named_vs_named_i_neq_j"]) for dk in keys]
        na = [float(per_drug_metrics[dk][m_name]["named_vs_anon_i_neq_j"]) for dk in keys]
        aa = [float(per_drug_metrics[dk][m_name]["anon_vs_anon_i_neq_j"]) for dk in keys]
        sc = [float(per_drug_metrics[dk][m_name]["same_cell_i_eq_j_diagnostic"]) for dk in keys]
        chance = 0.5 if m_name.startswith("des_nonzero") else None
        triarm_summaries[m_name] = summarize_triarm_metric(
            nn, na, aa, same_cell_vals=sc, chance_level=chance
        )

    # 3. Magnitude / Length / Cytotoxicity Shift (named vs anon_compound_001).
    def _shift_block(named_arr: Sequence[float], anon_arr: Sequence[float]) -> dict[str, Any]:
        nv = np.asarray(named_arr, dtype=np.float64)
        av = np.asarray(anon_arr, dtype=np.float64)
        return {
            "named": _summarize_scalar_stats(nv),
            "anon_compound_001": _summarize_scalar_stats(av),
            "delta_anon_minus_named": _summarize_scalar_stats(av - nv),
            "ratio_anon_over_named": _bootstrap_retention_ratio_ci(av, nv, baseline_chance=0.0),
            "wilcoxon_anon_vs_named_two_sided": _safe_wilcoxon(av, nv, alternative="two-sided"),
        }

    shifts = {
        "stage1_generated_tokens": _shift_block(
            [named_profiles[dk]["mean_generated_tokens"] for dk in keys],
            [anon_profiles[dk]["mean_generated_tokens"] for dk in keys],
        ),
        "stage1_unique_degs": _shift_block(
            [named_profiles[dk]["mean_n_unique_degs"] for dk in keys],
            [anon_profiles[dk]["mean_n_unique_degs"] for dk in keys],
        ),
        "stage1_unique_up": _shift_block(
            [named_profiles[dk]["mean_n_up"] for dk in keys],
            [anon_profiles[dk]["mean_n_up"] for dk in keys],
        ),
        "stage1_unique_down": _shift_block(
            [named_profiles[dk]["mean_n_down"] for dk in keys],
            [anon_profiles[dk]["mean_n_down"] for dk in keys],
        ),
        "stage2_l2_norm_mean_profile": _shift_block(
            [named_profiles[dk]["stage2_l2_norm_mean_profile"] for dk in keys],
            [anon_profiles[dk]["stage2_l2_norm_mean_profile"] for dk in keys],
        ),
        "stage2_l2_norm_mean_rep": _shift_block(
            [named_profiles[dk]["stage2_l2_norm_mean_rep"] for dk in keys],
            [anon_profiles[dk]["stage2_l2_norm_mean_rep"] for dk in keys],
        ),
        "szalai_axes": {},
    }

    for ax in ("acute_stress_z", "prolif_arrest_z", "szalai_combined"):
        z_named = np.asarray([szalai_named[dk][ax]["z"] for dk in keys], dtype=np.float64)
        z_anon = np.asarray([szalai_anon[dk][ax]["z"] for dk in keys], dtype=np.float64)
        shifts["szalai_axes"][ax] = {
            "named": {
                **_summarize_scalar_stats(z_named),
                "n_gt_2": int(np.sum(z_named > STRESS_ALERT_Z)),
                "n_gt_3": int(np.sum(z_named > STRESS_HIGH_Z)),
            },
            "anon_compound_001": {
                **_summarize_scalar_stats(z_anon),
                "n_gt_2": int(np.sum(z_anon > STRESS_ALERT_Z)),
                "n_gt_3": int(np.sum(z_anon > STRESS_HIGH_Z)),
            },
            "delta_anon_minus_named": _summarize_scalar_stats(z_anon - z_named),
            "wilcoxon_anon_vs_named_two_sided": _safe_wilcoxon(
                z_anon, z_named, alternative="two-sided"
            ),
            "alert_gt_2_flip_named_only": int(
                np.sum((z_named > STRESS_ALERT_Z) & (z_anon <= STRESS_ALERT_Z))
            ),
            "alert_gt_2_flip_anon_only": int(
                np.sum((z_named <= STRESS_ALERT_Z) & (z_anon > STRESS_ALERT_Z))
            ),
        }

    return {
        "n_drugs": int(k),
        "drugs": keys,
        "triarm_strict_i_neq_j_metrics": triarm_summaries,
        "magnitude_length_and_szalai_shifts": shifts,
        "pds_per_drug_named_vs_named": [float(v) for v in pds_tri["named_vs_named_per_drug"]],
        "pds_per_drug_named_vs_anon": [float(v) for v in pds_tri["named_vs_anon_per_drug"]],
        "pds_per_drug_anon_vs_anon": [float(v) for v in pds_tri["anon_vs_anon_per_drug"]],
    }


def _run_free_cross_run_audit_vs_v2_g2(
    *,
    manifest: Mapping[str, Any],
    named_profiles: Mapping[str, Mapping[str, Any]],
    assets: Mapping[str, Any],
    v2_g2_outputs_path: Path,
) -> dict[str, Any]:
    """Free ``$0`` cross-run reproducibility audit comparing 40 seen named drugs vs V2-G2."""
    if not v2_g2_outputs_path.is_file():
        return {
            "available": False,
            "reason": f"V2-G2 outputs file not found at {_portable_path_str(v2_g2_outputs_path)}",
        }

    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    raw_recs = _load_jsonl(v2_g2_outputs_path)
    g2_c05: dict[tuple[str, int], Mapping[str, Any]] = {}
    for rec in raw_recs:
        if rec.get("subgate") != "c_dose_0_5_uM" or rec.get("error") is not None:
            continue
        tid = str(rec.get("task_id") or "")
        parts = tid.split("|")
        if len(parts) >= 3:
            pk = parts[1].strip().lower()
            rep = int(rec.get("repeat_idx", -1))
            g2_c05[(pk, rep)] = rec

    seen_drugs = sorted(
        {
            str(t["panel_key"])
            for t in manifest["tasks"]
            if t["branch"] == BRANCH_NAMED and t["exposure_group"] == "seen_in_tahoe"
        }
    )
    b3_sha_by_drug_rep = {
        (str(t["panel_key"]), int(t["repeat_idx"])): str(t["prompt_sha256"])
        for t in manifest["tasks"]
        if t["branch"] == BRANCH_NAMED
    }

    tahoe_ds = assets["tahoe_controls"]
    tahoe_genes = tuple(str(g).strip().upper() for g in tahoe_ds.genes)
    tahoe_vocab_set = frozenset(tahoe_genes)
    decoder = assets["decoder_tahoe"]
    mean_delta = assets["mean_delta_tahoe"]
    ctrl_base_by_cell = {
        c: (
            tahoe_ds.expression_matrix[c],
            compute_mean_shift_baseline(tahoe_ds.expression_matrix[c], tahoe_genes, mean_delta),
        )
        for c in CELL_INDICES
    }

    matched_drugs: list[str] = []
    n_sha_exact = 0
    n_sha_checked = 0
    g2_profiles: dict[str, dict[str, Any]] = {}

    for dk in seen_drugs:
        if not all((dk, r) in g2_c05 for r in range(N_REPEATS)):
            continue
        matched_drugs.append(dk)
        rep_weights: list[dict[str, float]] = []
        rep_ranked: list[list[str]] = []
        rep_res: list[np.ndarray] = []
        rep_lfc: list[np.ndarray] = []
        rep_degs: list[int] = []
        for r in range(N_REPEATS):
            rec = g2_c05[(dk, r)]
            n_sha_checked += 1
            if str(rec.get("prompt_sha256")) == b3_sha_by_drug_rep.get((dk, r)):
                n_sha_exact += 1
            up, down, _st = parse_and_dedup_stage1(str(rec.get("raw_text") or ""), tahoe_vocab_set)
            w_rep = compute_stage1_reciprocal_weights(up, down)
            rep_weights.append(w_rep)
            rep_ranked.append(consensus_to_ranked_signed_tokens(w_rep))
            rep_degs.append(len(up) + len(down))
            ctrl_expr, baseline = ctrl_base_by_cell[int(rec["cell_idx"])]
            pred_raw, _ = decoder.reconstruct((up, down), tahoe_genes, ctrl_expr, baseline)
            pred_expr = np.maximum(np.float32(0.0), pred_raw)
            rep_res.append(pred_expr.astype(np.float64) - baseline.astype(np.float64))
            rep_lfc.append(pred_expr.astype(np.float64) - ctrl_expr.astype(np.float64))
        g2_profiles[dk] = {
            "rep_weights": rep_weights,
            "rep_ranked_tokens": rep_ranked,
            "rep_residual_deltas": np.stack(rep_res, axis=0),
            "rep_predicted_lfcs": np.stack(rep_lfc, axis=0),
            "mean_n_unique_degs": float(np.mean(rep_degs)),
            "stage2_l2_norm_mean_profile": float(np.linalg.norm(np.mean(rep_res, axis=0))),
        }

    if len(matched_drugs) < 2:
        return {"available": False, "reason": f"Only {len(matched_drugs)} matched V2-G2 drugs"}

    b3_tensor = np.stack(
        [named_profiles[dk]["rep_residual_deltas"] for dk in matched_drugs], axis=0
    )
    g2_tensor = np.stack([g2_profiles[dk]["rep_residual_deltas"] for dk in matched_drugs], axis=0)
    pds_cross = compute_strict_i_neq_j_pds_triarm(b3_tensor, g2_tensor, metric="cosine")

    rbo_nn: list[float] = []
    rbo_cross: list[float] = []
    sp_nn: list[float] = []
    sp_cross: list[float] = []
    des100_nn: list[float] = []
    des100_cross: list[float] = []

    for dk in matched_drugs:
        b3p = named_profiles[dk]
        g2p = g2_profiles[dk]
        rbo_tri = compute_symmetric_triarm_cell_comparison(
            b3p["rep_ranked_tokens"],
            g2p["rep_ranked_tokens"],
            lambda a, b: rank_biased_overlap(a, b, p=0.9, depth=50),
        )
        rbo_nn.append(float(rbo_tri["named_vs_named_i_neq_j"]))
        rbo_cross.append(float(rbo_tri["named_vs_anon_i_neq_j"]))

        sp_tri = compute_symmetric_triarm_cell_comparison(
            list(b3p["rep_residual_deltas"]),
            list(g2p["rep_residual_deltas"]),
            _safe_delta_spearman,
        )
        sp_nn.append(float(sp_tri["named_vs_named_i_neq_j"]))
        sp_cross.append(float(sp_tri["named_vs_anon_i_neq_j"]))

        des_tri = compute_symmetric_triarm_cell_comparison(
            list(b3p["rep_residual_deltas"]),
            list(g2p["rep_residual_deltas"]),
            lambda p_v, r_v: float(
                compute_des_vs_reference(p_v, r_v, top_k_list=(100,))["sign_concordance_top100"]
            ),
            directed=True,
        )
        des100_nn.append(float(des_tri["named_vs_named_i_neq_j"]))
        des100_cross.append(float(des_tri["named_vs_anon_i_neq_j"]))

    return {
        "available": True,
        "reference_run": "V2-G2 c_dose_0_5_uM",
        "n_seen_drugs_matched": len(matched_drugs),
        "prompt_sha256_exact_matches": int(n_sha_exact),
        "prompt_sha256_checked": int(n_sha_checked),
        "prompt_sha256_100pct_identical": bool(n_sha_exact == n_sha_checked and n_sha_checked > 0),
        "pds_cos_residual_delta": {
            "intra_b3_named_i_neq_j": _summarize_scalar_stats(pds_cross["named_vs_named_per_drug"]),
            "cross_b3_vs_v2g2_i_neq_j": _summarize_scalar_stats(
                pds_cross["named_vs_anon_per_drug"]
            ),
            "intra_v2g2_i_neq_j": _summarize_scalar_stats(pds_cross["anon_vs_anon_per_drug"]),
            "cross_over_intra_ratio": _bootstrap_retention_ratio_ci(
                pds_cross["named_vs_anon_per_drug"], pds_cross["named_vs_named_per_drug"]
            ),
        },
        "delta_spearman_residual_delta": {
            "intra_b3_named_i_neq_j": _summarize_scalar_stats(sp_nn),
            "cross_b3_vs_v2g2_i_neq_j": _summarize_scalar_stats(sp_cross),
            "cross_over_intra_ratio": _bootstrap_retention_ratio_ci(sp_cross, sp_nn),
            "wilcoxon_cross_vs_intra_two_sided": _safe_wilcoxon(sp_cross, sp_nn),
        },
        "des_sign_concordance_top100": {
            "intra_b3_named_i_neq_j": _summarize_scalar_stats(des100_nn),
            "cross_b3_vs_v2g2_i_neq_j": _summarize_scalar_stats(des100_cross),
            "cross_over_intra_ratio": _bootstrap_retention_ratio_ci(des100_cross, des100_nn),
        },
        "top50_rbo_09": {
            "intra_b3_named_i_neq_j": _summarize_scalar_stats(rbo_nn),
            "cross_b3_vs_v2g2_i_neq_j": _summarize_scalar_stats(rbo_cross),
            "cross_over_intra_ratio": _bootstrap_retention_ratio_ci(rbo_cross, rbo_nn),
        },
    }


def evaluate_v2_gate_b3_decision(
    *,
    overall: Mapping[str, Any],
    by_domain: Mapping[str, Mapping[str, Any]],
    by_exposure: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate pre-registered ``>= 80%`` retention decision & ``zero_shot_OOD`` policy."""
    ov_m = overall["triarm_strict_i_neq_j_metrics"]
    pds_ret_raw = float(
        ov_m["pds_cos_residual_delta"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
    )
    pds_ret_ac = float(
        ov_m["pds_cos_residual_delta"]["above_chance_retention_named_vs_anon"]["ratio"]
    )
    pds_na_mean = float(ov_m["pds_cos_residual_delta"]["named_vs_anon_i_neq_j"]["mean"])
    pds_nn_mean = float(ov_m["pds_cos_residual_delta"]["named_vs_named_i_neq_j"]["mean"])
    pds_aa_mean = float(ov_m["pds_cos_residual_delta"]["anon_vs_anon_i_neq_j"]["mean"])

    des100_ret = float(
        ov_m["des_sign_concordance_top100"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
    )
    des150_ret = float(
        ov_m["des_sign_concordance_top150"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
    )
    sp_res_ret = float(
        ov_m["delta_spearman_residual_delta"]["retention_named_vs_anon_over_named_vs_named"][
            "ratio"
        ]
    )
    sp_lfc_ret = float(
        ov_m["delta_spearman_predicted_lfc"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
    )
    rbo_ret = float(ov_m["top50_rbo_09"]["retention_named_vs_anon_over_named_vs_named"]["ratio"])
    jac_ret = float(ov_m["top50_jaccard"]["retention_named_vs_anon_over_named_vs_named"]["ratio"])

    aa_sp_consistency = float(
        ov_m["delta_spearman_residual_delta"]["consistency_anon_vs_anon_over_named_vs_named"][
            "ratio"
        ]
    )
    aa_rbo_consistency = float(
        ov_m["top50_rbo_09"]["consistency_anon_vs_anon_over_named_vs_named"]["ratio"]
    )

    onc_m = by_domain["intracellular_oncology"]["triarm_strict_i_neq_j_metrics"]
    uns_m = by_exposure["unseen_in_tahoe_and_l1000"]["triarm_strict_i_neq_j_metrics"]
    seen_m = by_exposure["seen_in_tahoe"]["triarm_strict_i_neq_j_metrics"]

    core_retentions = {
        "pds_cos_above_chance_retention": pds_ret_ac,
        "des_top100_retention": des100_ret,
        "delta_spearman_residual_delta_retention": sp_res_ret,
        "top50_rbo_09_retention": rbo_ret,
    }
    n_pass_80 = sum(1 for v in core_retentions.values() if v >= RETENTION_PASS_THRESHOLD)
    n_ge_50 = sum(1 for v in core_retentions.values() if v >= RETENTION_PARTIAL_THRESHOLD)

    if (
        pds_ret_ac >= RETENTION_PASS_THRESHOLD
        and des100_ret >= RETENTION_PASS_THRESHOLD
        and sp_res_ret >= RETENTION_PASS_THRESHOLD
        and rbo_ret >= RETENTION_PASS_THRESHOLD
        and float(
            uns_m["delta_spearman_residual_delta"]["retention_named_vs_anon_over_named_vs_named"][
                "ratio"
            ]
        )
        >= RETENTION_PARTIAL_THRESHOLD
    ):
        verdict = "PASS_STRUCTURAL_GENUINE"
        allow_blind_medchem = True
        require_name_warning = False
        policy_summary = (
            "google/cellgemma-e4b retains >= 80% of its strict i!=j stochastic ceiling across "
            "PDS_cos (above chance), DES top-100, delta-Spearman(residual_delta), & Top-50 RBO_0.9 "
            "when Drug name is masked to COMPOUND_001 with canonical SMILES held identical. "
            "In v0.2 (V2-S5/V2-S8), document genuine structural conditioning on anonymous SMILES "
            "under EvidenceTier='virtual_cell_gpu' and domain_status='zero_shot_OOD' while "
            "retaining domain/monoculture and 5.0 uM saturation caveats."
        )
    elif pds_na_mean < 0.60 or pds_ret_ac < 0.30 or n_ge_50 < 2:
        verdict = "FAIL_NAME_DEPENDENT"
        allow_blind_medchem = False
        require_name_warning = True
        policy_summary = (
            "Masking Drug name to COMPOUND_001 causes severe degradation in google/cellgemma-e4b "
            "despite identical canonical SMILES. In v0.2 (V2-S5/V2-S8), STRICTLY FORBID blind "
            "zero-shot medchem claims on proprietary anonymous SMILES, attach a mandatory "
            "name_dependent_warning whenever domain_status='zero_shot_OOD' or placeholder "
            "compound IDs are supplied, and document this empirical limit prominently in "
            "honest-limits.md and SKILL.md."
        )
    else:
        verdict = "PARTIAL_NAME_SENSITIVE"
        allow_blind_medchem = False
        require_name_warning = True
        policy_summary = (
            "google/cellgemma-e4b exhibits partial structural conditioning on anonymous SMILES "
            "without clearing the pre-registered >= 80% retention threshold across all 4 primary "
            "strict i!=j metrics (Drug name carries non-trivial prior signal alongside SMILES). "
            "In v0.2 (V2-S5/V2-S8), prohibit unhedged blind zero-shot medchem promises, emit an "
            "explicit name_sensitivity_warning in domain_status='zero_shot_OOD' outputs, and "
            "recommend experimental verification (Layer 1 / wet-lab) for novel unnamed compounds."
        )

    # Interpret anon_vs_anon consistency diagnostic (collapse vs shifted-but-consistent).
    if aa_sp_consistency >= 0.70 and aa_rbo_consistency >= 0.70:
        anon_regime = "consistent_structural_response_under_anonymous_label"
    elif aa_sp_consistency >= 0.40 or aa_rbo_consistency >= 0.40:
        anon_regime = "attenuated_partially_consistent_anonymous_response"
    else:
        anon_regime = "collapsed_or_noisy_anonymous_response"

    return {
        "gate": "V2-Gate-B3",
        "verdict": verdict,
        "anon_internal_consistency_regime": anon_regime,
        "pre_registered_threshold": RETENTION_PASS_THRESHOLD,
        "n_core_metrics_ge_80pct": int(n_pass_80),
        "n_core_metrics_ge_50pct": int(n_ge_50),
        "observed_overall_i_neq_j": {
            "pds_cos_named_vs_named": pds_nn_mean,
            "pds_cos_named_vs_anon": pds_na_mean,
            "pds_cos_anon_vs_anon": pds_aa_mean,
            "pds_cos_raw_retention": pds_ret_raw,
            "pds_cos_above_chance_retention": pds_ret_ac,
            "des_top100_retention": des100_ret,
            "des_top150_retention": des150_ret,
            "delta_spearman_residual_delta_retention": sp_res_ret,
            "delta_spearman_predicted_lfc_retention": sp_lfc_ret,
            "top50_rbo_09_retention": rbo_ret,
            "top50_jaccard_retention": jac_ret,
            "anon_vs_anon_delta_spearman_consistency_ratio": aa_sp_consistency,
            "anon_vs_anon_top50_rbo_consistency_ratio": aa_rbo_consistency,
        },
        "observed_stratified_retention": {
            "intracellular_oncology_pds_above_chance": float(
                onc_m["pds_cos_residual_delta"]["above_chance_retention_named_vs_anon"]["ratio"]
            ),
            "intracellular_oncology_delta_spearman_res": float(
                onc_m["delta_spearman_residual_delta"][
                    "retention_named_vs_anon_over_named_vs_named"
                ]["ratio"]
            ),
            "intracellular_oncology_top50_rbo_09": float(
                onc_m["top50_rbo_09"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
            ),
            "seen_in_tahoe_delta_spearman_res": float(
                seen_m["delta_spearman_residual_delta"][
                    "retention_named_vs_anon_over_named_vs_named"
                ]["ratio"]
            ),
            "seen_in_tahoe_top50_rbo_09": float(
                seen_m["top50_rbo_09"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
            ),
            "unseen_in_tahoe_and_l1000_delta_spearman_res": float(
                uns_m["delta_spearman_residual_delta"][
                    "retention_named_vs_anon_over_named_vs_named"
                ]["ratio"]
            ),
            "unseen_in_tahoe_and_l1000_top50_rbo_09": float(
                uns_m["top50_rbo_09"]["retention_named_vs_anon_over_named_vs_named"]["ratio"]
            ),
        },
        "v0_2_zero_shot_ood_policy": {
            "allow_blind_zero_shot_medchem_claims": bool(allow_blind_medchem),
            "require_name_sensitivity_warning": bool(require_name_warning),
            "evidence_tier": "virtual_cell_gpu",
            "disclosure_policy": policy_summary,
        },
        "criteria": {
            "PASS_STRUCTURAL_GENUINE": (
                "Overall strict i!=j retention >= 0.80 on PDS_cos (above chance), DES top-100, "
                "delta_spearman(residual_delta), AND Top-50 RBO_0.9 "
                "(with unseen delta_spearman >= 0.50)"
            ),
            "PARTIAL_NAME_SENSITIVE": (
                "Partial retention (does not clear >= 0.80 on all 4 core metrics, yet does not "
                "collapse below PDS < 0.60 / above-chance < 0.30 / < 2 metrics >= 0.50)"
            ),
            "FAIL_NAME_DEPENDENT": (
                "Severe collapse: named_vs_anon PDS_cos < 0.60 OR "
                "PDS above-chance retention < 0.30 "
                "OR fewer than 2 of 4 core metrics retain >= 0.50"
            ),
        },
    }


def analyze_v2_gate_b3(
    *,
    work_dir: Path = DEFAULT_WORK_DIR,
    indices_root: Path = DEFAULT_INDICES_ROOT,
    output_path: Path = DEFAULT_OUTPUT,
    v2_g2_outputs_path: Path = DEFAULT_V2_G2_OUTPUTS,
    artifacts_dir: Path | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Run 100% CPU offline analysis for ``V2-Gate-B3`` and emit ``benchmarks/v2_gate_b3.json``."""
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
    outputs_jsonl_path = work_dir / "runs" / "v2_gate_b3_outputs.jsonl"

    for req in (manifest_path, outputs_jsonl_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required V2-Gate-B3 artifact missing: {req}")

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

    assets = load_cellgemma_tahoe_assets(artifacts_dir=artifacts_dir, offline=offline)
    recon = _reconstruct_branch_profiles(
        manifest=manifest,
        output_records=output_records,
        assets=assets,
    )
    named_profiles = recon["profiles"][BRANCH_NAMED]
    anon_profiles = recon["profiles"][BRANCH_ANON]

    panel_drugs = list(manifest["panel_drugs"])
    all_keys = [str(e["panel_key"]) for e in panel_drugs]

    # Per-drug strict i != j tri-arm metrics (Stage 1 + Stage 2).
    per_drug_metrics: dict[str, dict[str, Any]] = {}
    for dk in all_keys:
        np_d = named_profiles[dk]
        ap_d = anon_profiles[dk]

        n_res = list(np_d["rep_residual_deltas"])
        a_res = list(ap_d["rep_residual_deltas"])
        n_lfc = list(np_d["rep_predicted_lfcs"])
        a_lfc = list(ap_d["rep_predicted_lfcs"])

        # Compute DES once per ordered replicate pair (top-100 & top-150).
        des_pairs: dict[tuple[str, int, str, int], dict[str, float]] = {}
        for i in range(N_REPEATS):
            des_pairs[("a", i, "n", i)] = compute_des_vs_reference(
                a_res[i], n_res[i], top_k_list=(100, 150)
            )
            for j in range(N_REPEATS):
                if i == j:
                    continue
                des_pairs[("n", i, "n", j)] = compute_des_vs_reference(
                    n_res[i], n_res[j], top_k_list=(100, 150)
                )
                des_pairs[("a", i, "a", j)] = compute_des_vs_reference(
                    a_res[i], a_res[j], top_k_list=(100, 150)
                )
                des_pairs[("a", i, "n", j)] = compute_des_vs_reference(
                    a_res[i], n_res[j], top_k_list=(100, 150)
                )

        des_tri_by_field: dict[str, dict[str, float | int]] = {}
        for dfield, out_name in (
            ("sign_concordance_top100", "des_sign_concordance_top100"),
            ("sign_concordance_top150", "des_sign_concordance_top150"),
            ("nonzero_pred_sign_concordance_top100", "des_nonzero_pred_sign_concordance_top100"),
            ("signed_top100_deg_jaccard", "des_signed_top100_deg_jaccard"),
        ):
            nn_v = [
                float(des_pairs[("n", i, "n", j)][dfield])
                for i in range(N_REPEATS)
                for j in range(N_REPEATS)
                if i != j
            ]
            aa_v = [
                float(des_pairs[("a", i, "a", j)][dfield])
                for i in range(N_REPEATS)
                for j in range(N_REPEATS)
                if i != j
            ]
            na_v = [
                float(des_pairs[("a", i, "n", j)][dfield])
                for i in range(N_REPEATS)
                for j in range(N_REPEATS)
                if i != j
            ]
            sc_v = [float(des_pairs[("a", i, "n", i)][dfield]) for i in range(N_REPEATS)]
            des_tri_by_field[out_name] = {
                "named_vs_named_i_neq_j": float(np.mean(nn_v)),
                "named_vs_anon_i_neq_j": float(np.mean(na_v)),
                "anon_vs_anon_i_neq_j": float(np.mean(aa_v)),
                "same_cell_i_eq_j_diagnostic": float(np.mean(sc_v)),
            }

        per_drug_metrics[dk] = {
            **des_tri_by_field,
            "delta_spearman_residual_delta": compute_symmetric_triarm_cell_comparison(
                n_res, a_res, _safe_delta_spearman
            ),
            "delta_spearman_predicted_lfc": compute_symmetric_triarm_cell_comparison(
                n_lfc, a_lfc, _safe_delta_spearman
            ),
            "residual_delta_cosine": compute_symmetric_triarm_cell_comparison(
                n_res, a_res, _safe_cosine
            ),
            "top50_rbo_09": compute_symmetric_triarm_cell_comparison(
                np_d["rep_ranked_tokens"],
                ap_d["rep_ranked_tokens"],
                lambda a, b: rank_biased_overlap(a, b, p=0.9, depth=50),
            ),
            "top50_jaccard": compute_symmetric_triarm_cell_comparison(
                np_d["rep_ranked_tokens"],
                ap_d["rep_ranked_tokens"],
                lambda a, b: signed_jaccard(a, b, 50),
            ),
            "w_bar_cosine": compute_symmetric_triarm_cell_comparison(
                np_d["rep_weights"], ap_d["rep_weights"], w_bar_cosine
            ),
            "consensus_3rep_top50_rbo_09_diagnostic": _safe_float(
                rank_biased_overlap(np_d["ranked_signed"], ap_d["ranked_signed"], p=0.9, depth=50)
            ),
            "consensus_3rep_top50_jaccard_diagnostic": _safe_float(
                signed_jaccard(np_d["ranked_signed"], ap_d["ranked_signed"], 50)
            ),
        }

    # Frozen Szalai anchors + per-drug decoupled Szalai scores.
    szalai_anchors = _load_frozen_szalai_anchors(indices_root)
    szalai_named = {
        dk: score_stage1_w_bar_decoupled_szalai(named_profiles[dk]["w_bar"], szalai_anchors)
        for dk in all_keys
    }
    szalai_anon = {
        dk: score_stage1_w_bar_decoupled_szalai(anon_profiles[dk]["w_bar"], szalai_anchors)
        for dk in all_keys
    }

    # Cohort slices: overall (50), by_domain (25 vs 25), by_exposure (40 vs 10).
    onc_keys = [
        e["panel_key"] for e in panel_drugs if e["domain_stratum"] == "intracellular_oncology"
    ]
    rest_keys = [e["panel_key"] for e in panel_drugs if e["domain_stratum"] == "rest"]
    seen_keys = [e["panel_key"] for e in panel_drugs if e["exposure_group"] == "seen_in_tahoe"]
    unseen_keys = [
        e["panel_key"] for e in panel_drugs if e["exposure_group"] == "unseen_in_tahoe_and_l1000"
    ]

    overall = evaluate_cohort_ablation_metrics(
        drug_keys=all_keys,
        named_profiles=named_profiles,
        anon_profiles=anon_profiles,
        szalai_named=szalai_named,
        szalai_anon=szalai_anon,
        per_drug_metrics=per_drug_metrics,
    )
    by_domain = {
        "intracellular_oncology": evaluate_cohort_ablation_metrics(
            drug_keys=onc_keys,
            named_profiles=named_profiles,
            anon_profiles=anon_profiles,
            szalai_named=szalai_named,
            szalai_anon=szalai_anon,
            per_drug_metrics=per_drug_metrics,
        ),
        "rest": evaluate_cohort_ablation_metrics(
            drug_keys=rest_keys,
            named_profiles=named_profiles,
            anon_profiles=anon_profiles,
            szalai_named=szalai_named,
            szalai_anon=szalai_anon,
            per_drug_metrics=per_drug_metrics,
        ),
    }
    by_exposure = {
        "seen_in_tahoe": evaluate_cohort_ablation_metrics(
            drug_keys=seen_keys,
            named_profiles=named_profiles,
            anon_profiles=anon_profiles,
            szalai_named=szalai_named,
            szalai_anon=szalai_anon,
            per_drug_metrics=per_drug_metrics,
        ),
        "unseen_in_tahoe_and_l1000": evaluate_cohort_ablation_metrics(
            drug_keys=unseen_keys,
            named_profiles=named_profiles,
            anon_profiles=anon_profiles,
            szalai_named=szalai_named,
            szalai_anon=szalai_anon,
            per_drug_metrics=per_drug_metrics,
        ),
    }

    # Between-group Mann-Whitney U tests on per-drug drop (named_vs_anon - named_vs_named).
    def _drop_vec(keys_sub: Sequence[str], metric_name: str) -> list[float]:
        return [
            float(per_drug_metrics[dk][metric_name]["named_vs_anon_i_neq_j"])
            - float(per_drug_metrics[dk][metric_name]["named_vs_named_i_neq_j"])
            for dk in keys_sub
        ]

    subgroup_contrasts = {
        "oncology_vs_rest_drop_mannwhitneyu": {
            m: _safe_mannwhitneyu(_drop_vec(onc_keys, m), _drop_vec(rest_keys, m))
            for m in (
                "delta_spearman_residual_delta",
                "des_sign_concordance_top100",
                "top50_rbo_09",
            )
        },
        "seen_vs_unseen_drop_mannwhitneyu": {
            m: _safe_mannwhitneyu(_drop_vec(seen_keys, m), _drop_vec(unseen_keys, m))
            for m in (
                "delta_spearman_residual_delta",
                "des_sign_concordance_top100",
                "top50_rbo_09",
            )
        },
    }

    # Free cross-run reproducibility audit ($0) vs V2-G2 c_dose_0_5_uM.
    cross_run_audit = _run_free_cross_run_audit_vs_v2_g2(
        manifest=manifest,
        named_profiles=named_profiles,
        assets=assets,
        v2_g2_outputs_path=v2_g2_outputs_path,
    )

    decision = evaluate_v2_gate_b3_decision(
        overall=overall,
        by_domain=by_domain,
        by_exposure=by_exposure,
    )

    # Compact per-drug transparency table (50 rows).
    pds_nn_map = dict(zip(all_keys, overall["pds_per_drug_named_vs_named"], strict=True))
    pds_na_map = dict(zip(all_keys, overall["pds_per_drug_named_vs_anon"], strict=True))
    pds_aa_map = dict(zip(all_keys, overall["pds_per_drug_anon_vs_anon"], strict=True))

    per_drug_table: list[dict[str, Any]] = []
    for entry in panel_drugs:
        dk = str(entry["panel_key"])
        pm = per_drug_metrics[dk]
        np_d = named_profiles[dk]
        ap_d = anon_profiles[dk]
        per_drug_table.append(
            {
                "panel_key": dk,
                "drug_name": entry["drug_name"],
                "desalted_inchikey14": entry["desalted_inchikey14"],
                "domain_stratum": entry["domain_stratum"],
                "sub_stratum": entry["sub_stratum"],
                "exposure_group": entry["exposure_group"],
                "moa": entry["moa"],
                "pds_cos_named_vs_named_i_neq_j": _safe_float(pds_nn_map[dk]),
                "pds_cos_named_vs_anon_i_neq_j": _safe_float(pds_na_map[dk]),
                "pds_cos_anon_vs_anon_i_neq_j": _safe_float(pds_aa_map[dk]),
                "des_top100_named_vs_named_i_neq_j": _safe_float(
                    pm["des_sign_concordance_top100"]["named_vs_named_i_neq_j"]
                ),
                "des_top100_named_vs_anon_i_neq_j": _safe_float(
                    pm["des_sign_concordance_top100"]["named_vs_anon_i_neq_j"]
                ),
                "des_top100_anon_vs_anon_i_neq_j": _safe_float(
                    pm["des_sign_concordance_top100"]["anon_vs_anon_i_neq_j"]
                ),
                "delta_spearman_res_named_vs_named_i_neq_j": _safe_float(
                    pm["delta_spearman_residual_delta"]["named_vs_named_i_neq_j"]
                ),
                "delta_spearman_res_named_vs_anon_i_neq_j": _safe_float(
                    pm["delta_spearman_residual_delta"]["named_vs_anon_i_neq_j"]
                ),
                "delta_spearman_res_anon_vs_anon_i_neq_j": _safe_float(
                    pm["delta_spearman_residual_delta"]["anon_vs_anon_i_neq_j"]
                ),
                "top50_rbo_09_named_vs_named_i_neq_j": _safe_float(
                    pm["top50_rbo_09"]["named_vs_named_i_neq_j"]
                ),
                "top50_rbo_09_named_vs_anon_i_neq_j": _safe_float(
                    pm["top50_rbo_09"]["named_vs_anon_i_neq_j"]
                ),
                "top50_rbo_09_anon_vs_anon_i_neq_j": _safe_float(
                    pm["top50_rbo_09"]["anon_vs_anon_i_neq_j"]
                ),
                "top50_jaccard_named_vs_anon_i_neq_j": _safe_float(
                    pm["top50_jaccard"]["named_vs_anon_i_neq_j"]
                ),
                "stage1_mean_gen_tokens_named": _safe_float(np_d["mean_generated_tokens"]),
                "stage1_mean_gen_tokens_anon": _safe_float(ap_d["mean_generated_tokens"]),
                "stage1_mean_unique_degs_named": _safe_float(np_d["mean_n_unique_degs"]),
                "stage1_mean_unique_degs_anon": _safe_float(ap_d["mean_n_unique_degs"]),
                "stage2_l2_norm_named": _safe_float(np_d["stage2_l2_norm_mean_profile"]),
                "stage2_l2_norm_anon": _safe_float(ap_d["stage2_l2_norm_mean_profile"]),
                "acute_stress_z_named": _safe_float(szalai_named[dk]["acute_stress_z"]["z"]),
                "acute_stress_z_anon": _safe_float(szalai_anon[dk]["acute_stress_z"]["z"]),
                "prolif_arrest_z_named": _safe_float(szalai_named[dk]["prolif_arrest_z"]["z"]),
                "prolif_arrest_z_anon": _safe_float(szalai_anon[dk]["prolif_arrest_z"]["z"]),
            }
        )

    # Strip per-drug PDS scratch arrays from cohort dicts to keep JSON crisp.
    def _clean_cohort(c: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in c.items() if not k.startswith("pds_per_drug_")}

    total_elapsed = time.perf_counter() - t_total
    payload = sanitize_json_payload(
        _sanitize_portable_paths_recursive(
            {
                "schema_version": "phenocel_v2_gate_b3_results_v1",
                "gate": "V2-Gate-B3",
                "title": "Drug name -> COMPOUND_001 Ablation in google/cellgemma-e4b",
                "evidence_tier": "virtual_cell_gpu",
                "license_tier": "commercial_safe",
                "upstream_model_license": "Apache-2.0",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "analysis_elapsed_seconds": _safe_float(total_elapsed),
                "research_use_only_notice": RESEARCH_USE_ONLY_NOTICE,
                "model": {
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "serving_engine": SERVING_ENGINE,
                    "concentration_um": CONCENTRATION_UM,
                    "anon_drug_name": ANON_DRUG_NAME,
                    "n_repeats": N_REPEATS,
                    "cell_indices": list(CELL_INDICES),
                    "max_model_len": MAX_MODEL_LEN,
                    "max_new_tokens": MAX_NEW_TOKENS,
                    "sampling": {
                        "temperature": SAMPLING_TEMPERATURE,
                        "top_p": SAMPLING_TOP_P,
                        "top_k": SAMPLING_TOP_K,
                    },
                },
                "environment": {
                    "python": platform.python_version(),
                    "numpy": str(np.__version__),
                    "scipy": str(scipy.__version__),
                    "pyarrow": str(pa.__version__),
                    "phenocel": importlib.metadata.version("phenocel"),
                    "offline": bool(offline),
                },
                "plan_provenance": {
                    "n_drugs": int(manifest["n_drugs"]),
                    "n_tasks": int(manifest["n_tasks"]),
                    "counts_by_domain": manifest["counts_by_domain"],
                    "counts_by_exposure": manifest["counts_by_exposure"],
                    "chemical_verification_counts": manifest["chemical_verification_counts"],
                    "unseen_selection_provenance": manifest["unseen_selection_provenance"],
                    "sha256_parity_audit": plan_summary.get("sha256_parity_audit"),
                },
                "gpu_execution_audit": {
                    "smoke_results_summary": {
                        "smoke_passed": smoke_results.get("smoke_passed"),
                        "n_smoke_tasks": smoke_results.get("n_smoke_tasks"),
                        "smoke_gpu_seconds": smoke_results.get("smoke_gpu_seconds"),
                        "smoke_gross_usd": smoke_results.get("smoke_gross_usd"),
                        "smoke_tokens_per_s": smoke_results.get("smoke_tokens_per_s"),
                    },
                    "run_summary": {
                        "gpu": run_summary.get("gpu"),
                        "gpu_name": run_summary.get("gpu_name"),
                        "max_budget_usd": run_summary.get("max_budget_usd"),
                        "remaining_budget_usd": run_summary.get("remaining_budget_usd"),
                        "smoke_gross_usd": run_summary.get("smoke_gross_usd"),
                        "run_active_gpu_seconds": run_summary.get("run_active_gpu_seconds"),
                        "run_gross_usd": run_summary.get("run_gross_usd"),
                        "combined_gpu_seconds": run_summary.get("combined_gpu_seconds"),
                        "combined_gross_usd": run_summary.get("combined_gross_usd"),
                        "within_budget": run_summary.get("within_budget"),
                        "total_unique_completed_local": run_summary.get(
                            "total_unique_completed_local"
                        ),
                        "worker_tokens_per_s": (
                            (run_summary.get("worker_result") or {}).get("tokens_per_s")
                        ),
                        "worker_errors_this_run": (
                            (run_summary.get("worker_result") or {}).get("errors_this_run")
                        ),
                        "worker_head500_malformed_token_rate": (
                            (run_summary.get("worker_result") or {}).get(
                                "head500_malformed_token_rate"
                            )
                        ),
                        "worker_n_commits": (
                            (run_summary.get("worker_result") or {}).get("n_commits")
                        ),
                        **compute_pre_restart_billing_audit(run_summary),
                    },
                },
                "reconstruction_audit": recon["audit"],
                "frozen_v01_szalai_anchors": szalai_anchors,
                "results": {
                    "overall_n50": _clean_cohort(overall),
                    "by_domain": {k: _clean_cohort(v) for k, v in by_domain.items()},
                    "by_exposure": {k: _clean_cohort(v) for k, v in by_exposure.items()},
                    "subgroup_contrasts": subgroup_contrasts,
                },
                "free_cross_run_audit_vs_v2_g2": cross_run_audit,
                "decision": decision,
                "per_drug_audit": per_drug_table,
            }
        )
    )

    write_json_strict(output_path, payload)
    obs = decision["observed_overall_i_neq_j"]
    print(
        f"[V2-Gate-B3 analyze] Wrote {_portable_path_str(output_path)} in {total_elapsed:.2f}s | "
        f"verdict={decision['verdict']} | "
        f"PDS_ret_ac={obs['pds_cos_above_chance_retention']:.3f} | "
        f"DES100_ret={obs['des_top100_retention']:.3f} | "
        f"dSp_res_ret={obs['delta_spearman_residual_delta_retention']:.3f} | "
        f"RBO50_ret={obs['top50_rbo_09_retention']:.3f}",
        flush=True,
    )
    return dict(payload)


# ---------------------------------------------------------------------------
# Modal App, Volumes, and V2GateB3VLLMWorker (guarded import; modal==1.7.0 safe)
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

    app = modal.App("phenocel-v2-gate-b3")
    gpu_app = modal.App("phenocel-v2-gate-b3-vllm")

    # Exact cached image from V2-G2 / S2B for instant Modal layer cache hit.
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
        timeout=1800,
        startup_timeout=900,
        scaledown_window=60,
        retries=modal.Retries(max_retries=0),
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    class V2GateB3VLLMWorker:
        """Warm single-container ``vllm==0.34.0`` worker for ``V2-Gate-B3``.

        NOTE: ``modal==1.7.0`` ``modal.parameter()`` ONLY supports ``int, str, bytes, bool``.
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
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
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
            """Execute the 4-task smoke test (2 drugs x 2 branches) and commit to staging."""
            t_method0 = time.perf_counter()
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_B3_PREFIX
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
                circuit_breaker_min_tasks=10000,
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
            """Execute all 300 paired tasks in one warm L40S container with <=100-task commits."""
            t_method0 = time.perf_counter()
            staging_vol.reload()
            staging_root = Path(STAGING_MOUNT_PATH) / STAGING_B3_PREFIX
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

            out_path = staging_root / "runs" / "v2_gate_b3_outputs.jsonl"
            skip_path = staging_root / "runs" / "v2_gate_b3_skipped.jsonl"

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
        for fname in ("templates.json", "manifest.json", "smoke_tasks.json"):
            if not (manifests_dir / fname).is_file():
                raise FileNotFoundError(
                    f"Missing {manifests_dir / fname}. Run `--stage plan` first."
                )
        files_to_upload = [p for p in manifests_dir.glob("*.json") if p.is_file()]
        with staging_vol.batch_upload(force=True) as batch:
            for local_file in files_to_upload:
                remote = f"/{STAGING_B3_PREFIX}/manifests/{local_file.name}"
                batch.put_file(str(local_file), remote)
        print(
            f"[V2-Gate-B3 staging] Uploaded {len(files_to_upload)} manifest files to "
            f"{STAGING_VOLUME_NAME}:/{STAGING_B3_PREFIX}/manifests/"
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
        for fname in ("v2_gate_b3_outputs.jsonl", "v2_gate_b3_skipped.jsonl"):
            ok = _download_staging_file(
                f"{STAGING_B3_PREFIX}/runs/{fname}",
                work_dir / "runs" / fname,
            )
            downloaded[fname] = ok
            print(f"[V2-Gate-B3 download] {fname} -> {'OK' if ok else 'ABSENT'}")
        return downloaded

    @app.local_entrypoint()
    def main(
        stage: str = "plan",
        max_budget_usd: str = "0.50",
        prior_run_usd: str = "0.0",
        gpu: str = DEFAULT_GPU,
        resume: bool = True,
        offline: bool = False,
        checkpoint_tasks: int = DEFAULT_CHECKPOINT_TASKS,
        max_num_seqs: int = 128,
        gpu_memory_utilization: str = "0.92",
        enable_prefix_caching: int = 1,
        work_dir: str = str(DEFAULT_WORK_DIR),
        v2_cache: str = str(DEFAULT_V2_CACHE),
        s3c_cache: str = str(DEFAULT_S3C_CACHE),
        catalog_dir: str = str(DEFAULT_CATALOG_DIR),
        indices_root: str = str(DEFAULT_INDICES_ROOT),
        v2_g2_outputs: str = str(DEFAULT_V2_G2_OUTPUTS),
        output: str = str(DEFAULT_OUTPUT),
        artifacts_dir: str = "",
    ) -> None:
        """Modal CLI entrypoint for V2-Gate-B3: ``plan | smoke | run | download | analyze``."""
        norm_stage = stage.strip().lower().replace("-", "_")
        if norm_stage not in SUPPORTED_STAGES:
            raise ValueError(f"Unsupported --stage {stage!r}; expected one of {SUPPORTED_STAGES}")

        w_dir = Path(work_dir)
        v2_c = Path(v2_cache)
        s3c_c = Path(s3c_cache)
        c_dir = Path(catalog_dir)
        i_root = Path(indices_root)
        a_dir = Path(artifacts_dir) if artifacts_dir.strip() else None
        cap_usd = float(max_budget_usd)

        if norm_stage == "plan":
            summary = plan_v2_gate_b3(
                work_dir=w_dir,
                v2_cache=v2_c,
                s3c_cache=s3c_c,
                catalog_dir=c_dir,
                artifacts_dir=a_dir,
                offline=bool(offline),
            )
            print(
                f"[V2-Gate-B3 plan] drugs={summary['n_drugs']}, tasks={summary['n_tasks_total']}, "
                f"smoke={summary['n_smoke_tasks']}, "
                f"sha256_all_passed={summary['sha256_parity_audit']['all_passed']}"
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
                f"[V2-Gate-B3 smoke] Launching 4-task smoke test on {gpu} "
                f"(vllm==0.34.0, max_model_len={MAX_MODEL_LEN}, max_num_seqs={max_num_seqs}, "
                f"mem={gpu_memory_utilization}, prefix={bool(enable_prefix_caching)})..."
            )
            with gpu_app.run():
                worker_cls = V2GateB3VLLMWorker.with_options(
                    gpu=gpu,
                    max_containers=1,
                    timeout=1800,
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
                f"{STAGING_B3_PREFIX}/smoke/smoke_outputs.jsonl",
                smoke_jsonl_local,
            )
            _download_staging_file(
                f"{STAGING_B3_PREFIX}/smoke/smoke_skipped.jsonl",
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
            write_json_strict(smoke_results_path, smoke_results)
            cp = smoke_results["cost_projection"]
            print(
                f"[V2-Gate-B3 smoke] Saved {smoke_results_path} | "
                f"smoke_passed={smoke_results['smoke_passed']} | "
                f"max_prompt_tok={smoke_results['max_prompt_tokens']} | "
                f"smoke_tok/s={smoke_results['smoke_tokens_per_s']:.1f} | "
                f"smoke_usd=${smoke_results['smoke_gross_usd']:.4f} | "
                f"remaining=${cp['remaining_budget_usd']:.4f} | "
                f"proj_total=${cp['projected_total_usd_with_margin']:.4f} <= ${cap_usd:.2f}"
            )
            if not smoke_results["smoke_passed"]:
                print(
                    f"[V2-Gate-B3 smoke] FAILURES: {smoke_results['gate_failures']}",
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
            prior_usd = float(prior_run_usd)
            pf = validate_preflight_cumulative_budget(
                smoke_data, cap_usd, gpu=gpu, prior_run_gross_usd=prior_usd
            )
            smoke_usd = float(pf["smoke_gross_usd"])
            remaining_usd = float(pf["remaining_budget_usd"])
            proj_run_usd = float(pf["proj_run_usd"])
            proj_total_usd = float(pf["proj_total_usd"])
            hourly_usd = float(pf["hourly_usd"])
            max_run_gpu_sec = int(pf["max_run_gpu_sec"])

            print(
                f"[V2-Gate-B3 run] Cumulative Pre-flight PASS: smoke=${smoke_usd:.4f} + "
                f"prior_run=${prior_usd:.4f} + proj_run=${proj_run_usd:.4f} = "
                f"${proj_total_usd:.4f} <= ${cap_usd:.2f} | "
                f"remaining_budget_usd=${remaining_usd:.4f} "
                f"(hard mid-run GPU cap={max_run_gpu_sec}s)"
            )
            _upload_manifests_to_staging(w_dir)

            with gpu_app.run():
                worker_cls = V2GateB3VLLMWorker.with_options(
                    gpu=gpu,
                    max_containers=1,
                    timeout=1800,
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
            prior_gpu_seconds = (prior_usd / hourly_usd) * 3600.0 if prior_usd > 0.0 else 0.0
            combined_gpu_seconds = (
                float(smoke_data.get("smoke_gpu_seconds", 0.0))
                + prior_gpu_seconds
                + run_gpu_seconds
            )
            combined_gross_usd = smoke_usd + prior_usd + run_gross_usd

            outputs_local = w_dir / "runs" / "v2_gate_b3_outputs.jsonl"
            all_completed_keys = load_completed_task_keys(outputs_local)

            run_summary = sanitize_json_payload(
                {
                    "schema_version": "phenocel_v2_gate_b3_run_summary_v1",
                    "timestamp_utc": datetime.now(UTC).isoformat(),
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "serving_engine": SERVING_ENGINE,
                    "gpu": gpu,
                    "gpu_name": str(run_res.get("gpu_name") or gpu),
                    "gpu_hourly_usd": hourly_usd,
                    "max_budget_usd": cap_usd,
                    "prior_run_gross_usd": float(prior_usd),
                    "remaining_budget_usd": remaining_usd,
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
            write_json_strict(run_summary_path, run_summary)
            print(
                f"[V2-Gate-B3 run] Saved {run_summary_path} | "
                f"completed={run_res['completed_this_run']}, "
                f"resumed={run_res['skipped_resumed']}, "
                f"errors={run_res['errors_this_run']}, "
                f"unique_local={len(all_completed_keys)}/300 | "
                f"tok/s={run_res['tokens_per_s']:.1f} | "
                f"run_gpu={run_gpu_seconds:.1f}s (${run_gross_usd:.4f}) | "
                f"combined=${combined_gross_usd:.4f} <= ${cap_usd:.2f}"
            )
            return

        if norm_stage == "download":
            _download_run_outputs(w_dir)
            return

        if norm_stage == "analyze":
            analyze_v2_gate_b3(
                work_dir=w_dir,
                indices_root=i_root,
                output_path=Path(output),
                v2_g2_outputs_path=Path(v2_g2_outputs),
                artifacts_dir=a_dir,
                offline=bool(offline),
            )
            return


# ---------------------------------------------------------------------------
# Pure-CPU CLI Entrypoint (Zero-Modal, Zero-PyTorch)
# ---------------------------------------------------------------------------


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "PhenoCel V2-Gate-B3 (Drug name -> COMPOUND_001) planner, Modal runner & analyzer."
        )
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
    parser.add_argument("--s3c-cache", type=Path, default=DEFAULT_S3C_CACHE)
    parser.add_argument("--catalog-dir", type=Path, default=DEFAULT_CATALOG_DIR)
    parser.add_argument("--indices-root", type=Path, default=DEFAULT_INDICES_ROOT)
    parser.add_argument("--v2-g2-outputs", type=Path, default=DEFAULT_V2_G2_OUTPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--max-budget-usd", type=float, default=DEFAULT_MAX_BUDGET_USD)
    parser.add_argument("--prior-run-usd", type=float, default=0.0)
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
            f"scripts/run_v2_gate_b3_gpu.py --stage {stage}`.",
            file=sys.stderr,
        )
        return 2

    if stage == "plan":
        summary = plan_v2_gate_b3(
            work_dir=args.work_dir,
            v2_cache=args.v2_cache,
            s3c_cache=args.s3c_cache,
            catalog_dir=args.catalog_dir,
            artifacts_dir=args.artifacts_dir,
            offline=bool(args.offline),
        )
        print(
            f"[V2-Gate-B3 plan] drugs={summary['n_drugs']}, tasks={summary['n_tasks_total']}, "
            f"smoke={summary['n_smoke_tasks']}, "
            f"sha256_all_passed={summary['sha256_parity_audit']['all_passed']}, "
            f"unseen_drugs={[d['panel_key'] for d in summary['unseen_final_drugs']]}"
        )
        return 0

    if stage == "analyze":
        analyze_v2_gate_b3(
            work_dir=args.work_dir,
            indices_root=args.indices_root,
            output_path=args.output,
            v2_g2_outputs_path=args.v2_g2_outputs,
            artifacts_dir=args.artifacts_dir,
            offline=bool(args.offline),
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
