"""Local GPU ``transformers`` Stage 1 backend with Gate 5 safe quantization invariants.

Zero-PyTorch core invariant: ``torch``, ``transformers``, ``accelerate``, and
``bitsandbytes`` are NEVER imported at module top level. They are loaded
strictly via ``importlib.import_module(...)`` inside ``_load_model()`` (and on
demand in ``audit_quantized_model()`` when module stubs are not injected).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import time
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Any, Final, Literal, Self

from phenocel.predictors.cellgemma.base import (
    MODEL_ID,
    MODEL_REVISION,
    BackendUnavailableError,
    SamplingParams,
    Stage1Generation,
)
from phenocel.schemas import BackendType, Modality, QuantizationType

# Exact verified skip list from Gate 5 (scripts/benchmark_quantization.py):
# transformers==5.25.0 disables get_keys_to_not_convert() when llm_int8_skip_modules
# is non-None, so "lm_head" MUST be explicitly listed alongside embeddings and PLE!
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

_LOCAL_QUANT_MODES: Final[frozenset[str]] = frozenset({"bf16", "int8", "nf4"})


def build_bnb_config_kwargs(
    quantization: Literal["bf16", "int8", "nf4"],
) -> dict[str, Any] | None:
    """Return ``BitsAndBytesConfig`` keyword arguments enforcing Gate 5 PLE/embedding safety."""
    if quantization == "bf16":
        return None
    if quantization == "int8":
        return {
            "load_in_8bit": True,
            "llm_int8_threshold": 6.0,
            "llm_int8_skip_modules": list(BNB_SKIP_MODULES),
        }
    if quantization == "nf4":
        return {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "llm_int8_skip_modules": list(BNB_SKIP_MODULES),
        }
    raise ValueError(
        f"Unsupported local quantization {quantization!r}; expected 'bf16', 'int8', or 'nf4'"
    )


def build_precision_warning(
    quantization: QuantizationType,
    modality: Modality | None = None,
) -> str | None:
    """Build Gate 5 precision warning differentiating small-molecule vs CRISPRi fidelity."""
    if quantization in ("bf16", "n/a"):
        return None

    if quantization == "nf4":
        crispr_prefix = (
            "[CRISPRi local-quantization advisory] "
            if modality == "crispr_knockdown"
            else ""
        )
        return (
            f"{crispr_prefix}Quantized nf4 inference active (embeddings, lm_head, and all "
            "85 PLE linears kept in bfloat16): Gate 5 measured 99.4% PDS_L1 (100.5% PDS_cos) and "
            "93.7% global Top-50 RBO retention (viable for small molecules), but higher ordinal "
            "dispersion on CRISPRi K562 (71.2% RBO vs 81.6% in int8; greedy ABL1 probe 0.254 vs "
            "0.848). Use int8 or bf16 for high-fidelity local CRISPRi simulation."
        )

    if quantization == "int8":
        return (
            "Quantized int8 inference active (embeddings, lm_head, and all 85 PLE linears "
            "kept in bfloat16): Gate 5 measured 99.5% PDS_L1 (99.8% PDS_cos), 99.8% global "
            "Top-50 RBO, and 81.6% CRISPRi K562 RBO retention at ~2.88x slower decode latency "
            "than bf16."
        )

    raise ValueError(f"Unsupported quantization {quantization!r}")


def validate_pretokenized_prompt(
    token_ids: Sequence[int],
    bos_token_id: int | None,
) -> list[int]:
    """Validate pre-tokenized prompt IDs (non-empty and single leading ``<bos>``)."""
    if not token_ids:
        raise ValueError("Pre-tokenized prompt must be non-empty")

    ids: list[int] = []
    for idx, tok in enumerate(token_ids):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"token_ids[{idx}] must be an int (got {tok!r})")
        ids.append(int(tok))

    if bos_token_id is not None:
        if isinstance(bos_token_id, bool) or not isinstance(bos_token_id, int) or bos_token_id < 0:
            raise ValueError(
                f"bos_token_id must be None or a non-negative int (got {bos_token_id!r})"
            )
        if ids[0] != bos_token_id:
            raise ValueError(
                f"Pre-tokenized prompt must start with bos_token_id={bos_token_id} (got {ids[0]})"
            )
        if len(ids) >= 2 and ids[1] == bos_token_id:
            raise ValueError(
                f"Double <bos> detected in pre-tokenized prompt: [{ids[0]}, {ids[1]}] "
                f"(bos_token_id={bos_token_id}); ensure add_special_tokens=False"
            )
    return ids


def build_left_padded_batch(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Left-pad variable-length token ID sequences and produce matching attention masks."""
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
        raise ValueError(f"pad_token_id must be an int (got {pad_token_id!r})")
    if not sequences:
        raise ValueError("sequences must be non-empty")

    normalized: list[list[int]] = []
    max_len = 0
    for idx, seq in enumerate(sequences):
        if not seq:
            raise ValueError(f"sequences[{idx}] must be non-empty")
        seq_list: list[int] = []
        for tok in seq:
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise ValueError(f"sequences[{idx}] contains non-int token {tok!r}")
            seq_list.append(int(tok))
        normalized.append(seq_list)
        if len(seq_list) > max_len:
            max_len = len(seq_list)

    padded_ids: list[list[int]] = []
    attention_masks: list[list[int]] = []
    for seq_list in normalized:
        pad_len = max_len - len(seq_list)
        padded_ids.append([int(pad_token_id)] * pad_len + seq_list)
        attention_masks.append([0] * pad_len + [1] * len(seq_list))
    return padded_ids, attention_masks


def trim_generated_token_ids(
    generated_ids: Sequence[int],
    *,
    stop_token_ids: AbstractSet[int],
    pad_token_id: int,
    max_new_tokens: int,
) -> tuple[list[int], int, str]:
    """Trim generated token IDs at first stop token or trailing pad tokens."""
    if (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens < 1
    ):
        raise ValueError(f"max_new_tokens must be >= 1 (got {max_new_tokens!r})")

    ids = [int(tok) for tok in generated_ids]
    for idx, tok in enumerate(ids):
        if tok in stop_token_ids:
            return ids[:idx], idx + 1, "eos_or_eot"

    trimmed = list(ids)
    while trimmed and trimmed[-1] == pad_token_id:
        trimmed.pop()

    gen_count = len(trimmed)
    finish_reason = "length" if gen_count >= max_new_tokens else "eos_or_eot"
    return trimmed, gen_count, finish_reason


def audit_quantized_model(
    model: Any,
    quant_mode: Literal["bf16", "int8", "nf4"],
    *,
    require_cuda: bool = True,
    expected_cuda_index: int = 0,
    expected_num_layers: int | None = None,
    torch_mod: Any | None = None,
    bnb_mod: Any | None = None,
) -> dict[str, Any]:
    """Programmatically verify ALL Gate 5 ``Gemma4ForCausalLM`` quantization invariants.

    Accepts optional injectable ``torch_mod`` and ``bnb_mod`` so unit tests can
    audit every failure and pass path on CPU without installing PyTorch.
    """
    if quant_mode not in _LOCAL_QUANT_MODES:
        raise ValueError(
            f"Unsupported quant_mode={quant_mode!r}; expected one of ('bf16', 'int8', 'nf4')"
        )
    if isinstance(expected_cuda_index, bool) or expected_cuda_index < 0:
        raise ValueError(
            f"expected_cuda_index must be a non-negative integer, got {expected_cuda_index!r}"
        )

    torch_lib = torch_mod if torch_mod is not None else importlib.import_module("torch")

    bnb_linear8: type[Any] | None = None
    bnb_linear4: type[Any] | None = None
    if quant_mode in ("int8", "nf4"):
        bnb_lib = bnb_mod if bnb_mod is not None else importlib.import_module("bitsandbytes")
        bnb_linear8 = bnb_lib.nn.Linear8bitLt
        bnb_linear4 = bnb_lib.nn.Linear4bit

    violations: list[str] = []

    # 1. Verify 100% of parameters reside on target CUDA device (zero CPU/meta offload).
    expected_cuda_dev = f"cuda:{expected_cuda_index}"
    param_devices: dict[str, int] = {}
    n_params_checked = 0
    for pname, param in model.named_parameters():
        n_params_checked += 1
        dev_str = str(param.device)
        param_devices[dev_str] = param_devices.get(dev_str, 0) + 1
        if (
            require_cuda
            and (param.device.type != "cuda" or param.device.index != expected_cuda_index)
            and len(violations) < 20
        ):
            violations.append(
                f"Parameter {pname!r} on {dev_str}, expected {expected_cuda_dev}"
            )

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

    if embed_tokens is None or not isinstance(embed_tokens, torch_lib.nn.Embedding):
        violations.append(f"model.model.embed_tokens missing or not nn.Embedding: {embed_tokens!r}")
    elif embed_tokens.weight.dtype != torch_lib.bfloat16:
        violations.append(
            f"model.model.embed_tokens.weight.dtype={embed_tokens.weight.dtype}, expected bfloat16"
        )

    if embed_ple is None or not isinstance(embed_ple, torch_lib.nn.Embedding):
        violations.append(
            f"model.model.embed_tokens_per_layer missing or not nn.Embedding: {embed_ple!r}"
        )
    elif embed_ple.weight.dtype != torch_lib.bfloat16:
        violations.append(
            f"model.model.embed_tokens_per_layer.weight.dtype={embed_ple.weight.dtype}, "
            "expected bfloat16"
        )

    lm_head_tied = False
    if lm_head is None or type(lm_head) is not torch_lib.nn.Linear:
        violations.append(
            f"model.lm_head must be exact torch.nn.Linear (got {type(lm_head).__name__})"
        )
    else:
        if lm_head.weight.dtype != torch_lib.bfloat16:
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

    if ple_model_proj is None or type(ple_model_proj) is not torch_lib.nn.Linear:
        violations.append(
            "model.model.per_layer_model_projection must be exact torch.nn.Linear "
            f"(got {type(ple_model_proj).__name__})"
        )
    elif ple_model_proj.weight.dtype != torch_lib.bfloat16:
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
        is_linear = isinstance(mod, torch_lib.nn.Linear)
        is_embed = isinstance(mod, torch_lib.nn.Embedding)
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
        is_exact_linear = type(mod) is torch_lib.nn.Linear

        if is_embed:
            if mod.weight.dtype == torch_lib.bfloat16:
                counts["embed_bf16"] += 1
            else:
                violations.append(f"Embedding {full_name!r} has dtype {w_dtype}, expected bfloat16")
            continue

        if leaf == "lm_head":
            if is_exact_linear and mod.weight.dtype == torch_lib.bfloat16:
                counts["lm_head_bf16"] += 1
            continue

        if leaf in PLE_LINEAR_NAMES:
            if not is_exact_linear or mod.weight.dtype != torch_lib.bfloat16:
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
                if not is_exact_linear or mod.weight.dtype != torch_lib.bfloat16:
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

    audit_report: dict[str, Any] = {
        "quant_mode": quant_mode,
        "passed": len(violations) == 0,
        "violations": violations,
        "n_params_checked": n_params_checked,
        "param_devices": param_devices,
        "expected_cuda_device": expected_cuda_dev if require_cuda else None,
        "all_params_on_target_cuda": (
            list(param_devices.keys()) == [expected_cuda_dev] if require_cuda else True
        ),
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


class LocalTransformersBackend:
    """Lazy-loading local GPU ``transformers`` backend for ``google/cellgemma-e4b``."""

    def __init__(
        self,
        *,
        model_id: str = MODEL_ID,
        model_revision: str = MODEL_REVISION,
        model_path: str | Path | None = None,
        quantization: Literal["bf16", "int8", "nf4"] = "nf4",
        device: str = "cuda:0",
        local_files_only: bool = False,
        require_cuda_audit: bool = True,
    ) -> None:
        if not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not model_revision.strip():
            raise ValueError("model_revision must be a non-empty string")
        if quantization not in _LOCAL_QUANT_MODES:
            raise ValueError(
                f"Unsupported quantization {quantization!r}; expected 'bf16', 'int8', or 'nf4'"
            )
        if not device.strip():
            raise ValueError("device must be a non-empty string")

        self._model_id: str = model_id.strip()
        self._model_revision: str = model_revision.strip()
        self._model_path: Path | None = Path(model_path) if model_path is not None else None
        self._quantization: Literal["bf16", "int8", "nf4"] = quantization
        self._device: str = device.strip()
        self._local_files_only: bool = bool(local_files_only)
        self._require_cuda_audit: bool = bool(require_cuda_audit)

        self._torch: Any = None
        self._transformers: Any = None
        self._bnb: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._audit_report: dict[str, Any] | None = None

    @property
    def backend_type(self) -> BackendType:
        return "local_transformers"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    @property
    def quantization(self) -> QuantizationType:
        return self._quantization

    @property
    def precision_warning(self) -> str | None:
        return build_precision_warning(self._quantization)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def audit_report(self) -> dict[str, Any] | None:
        return self._audit_report

    def precision_warning_for(self, modality: Modality | None = None) -> str | None:
        """Return a modality-aware Gate 5 precision warning."""
        return build_precision_warning(self._quantization, modality=modality)

    def _resolve_device_map(self) -> dict[str, Any]:
        if self._device == "cuda":
            return {"": 0}
        if self._device.startswith("cuda:"):
            idx_str = self._device.split(":", 1)[1]
            if idx_str.isdigit():
                return {"": int(idx_str)}
        return {"": self._device}

    def _resolve_cuda_index(self) -> int:
        if self._device.startswith("cuda:"):
            idx_str = self._device.split(":", 1)[1]
            if idx_str.isdigit():
                return int(idx_str)
        return 0

    def _load_model(self) -> None:
        """Lazily import optional ML dependencies, load model, and run Gate 5 audit."""
        if self._model is not None:
            return

        required_mods = ["torch", "transformers"]
        if self._quantization in ("int8", "nf4"):
            required_mods.append("bitsandbytes")

        loaded: dict[str, Any] = {}
        for mod_name in required_mods:
            try:
                loaded[mod_name] = importlib.import_module(mod_name)
            except ImportError as exc:
                raise BackendUnavailableError(
                    f"LocalTransformersBackend requires optional dependency {mod_name!r}. "
                    'Install local GPU extras with: pip install "phenocel[inference-local]"'
                ) from exc

        torch_mod = loaded["torch"]
        transformers_mod = loaded["transformers"]
        bnb_mod = loaded.get("bitsandbytes")

        # Silence per-matmul MatMul8bitLt cast warning spam (S3B operational trap).
        logging.getLogger("bitsandbytes").setLevel(logging.ERROR)
        logging.getLogger("bitsandbytes.autograd._functions").setLevel(logging.ERROR)

        source = str(self._model_path) if self._model_path is not None else self._model_id
        tok_kwargs: dict[str, Any] = {"local_files_only": self._local_files_only}
        if self._model_path is None:
            tok_kwargs["revision"] = self._model_revision

        tokenizer = transformers_mod.AutoTokenizer.from_pretrained(source, **tok_kwargs)
        tokenizer.padding_side = "left"

        load_kwargs: dict[str, Any] = {
            "dtype": torch_mod.bfloat16,
            "attn_implementation": "sdpa",
            "device_map": self._resolve_device_map(),
            "local_files_only": self._local_files_only,
        }
        if self._model_path is None:
            load_kwargs["revision"] = self._model_revision

        bnb_kwargs = build_bnb_config_kwargs(self._quantization)
        if bnb_kwargs is not None:
            resolved_bnb = dict(bnb_kwargs)
            if resolved_bnb.get("bnb_4bit_compute_dtype") == "bfloat16":
                resolved_bnb["bnb_4bit_compute_dtype"] = torch_mod.bfloat16
            load_kwargs["quantization_config"] = transformers_mod.BitsAndBytesConfig(
                **resolved_bnb
            )

        model = transformers_mod.AutoModelForCausalLM.from_pretrained(source, **load_kwargs)
        model.eval()

        audit = audit_quantized_model(
            model,
            self._quantization,
            require_cuda=self._require_cuda_audit,
            expected_cuda_index=self._resolve_cuda_index(),
            torch_mod=torch_mod,
            bnb_mod=bnb_mod,
        )

        self._torch = torch_mod
        self._transformers = transformers_mod
        self._bnb = bnb_mod
        self._tokenizer = tokenizer
        self._model = model
        self._audit_report = audit

    def _generate_sync(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        self._load_model()

        torch_mod = self._torch
        transformers_mod = self._transformers
        tokenizer = self._tokenizer
        model = self._model

        bos_id = getattr(tokenizer, "bos_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", None)
        eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

        stop_token_ids: list[int] = []
        for candidate in (eos_id, eot_id):
            if (
                candidate is not None
                and not isinstance(candidate, bool)
                and isinstance(candidate, int)
                and candidate >= 0
                and candidate not in stop_token_ids
            ):
                stop_token_ids.append(int(candidate))
        if not stop_token_ids:
            raise RuntimeError(
                "Tokenizer failed to provide valid eos_token_id or <turn|> token ID"
            )

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = stop_token_ids[0]
        pad_id = int(pad_id)

        token_id_lists: list[list[int]] = []
        for prompt in prompts:
            encoded = tokenizer(prompt, add_special_tokens=False)
            raw_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
            token_id_lists.append(validate_pretokenized_prompt(raw_ids, bos_token_id=bos_id))

        padded_ids, attn_mask = build_left_padded_batch(token_id_lists, pad_id)
        prompt_padded_len = len(padded_ids[0])

        input_ids_t = torch_mod.tensor(padded_ids, dtype=torch_mod.long, device=self._device)
        attention_mask_t = torch_mod.tensor(attn_mask, dtype=torch_mod.long, device=self._device)

        do_sample = params.temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "do_sample": do_sample,
            "max_new_tokens": int(params.max_new_tokens),
            "pad_token_id": pad_id,
            "eos_token_id": list(stop_token_ids),
            "use_cache": True,
        }
        if bos_id is not None:
            gen_kwargs["bos_token_id"] = int(bos_id)
        if do_sample:
            gen_kwargs["temperature"] = float(params.temperature)
            gen_kwargs["top_p"] = float(params.top_p)
            gen_kwargs["top_k"] = int(params.top_k)
        gen_cfg = transformers_mod.GenerationConfig(**gen_kwargs)

        if params.seed is not None:
            torch_mod.manual_seed(int(params.seed))
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.manual_seed_all(int(params.seed))

        t0 = time.perf_counter()
        with torch_mod.inference_mode():
            out_ids = model.generate(
                input_ids=input_ids_t,
                attention_mask=attention_mask_t,
                generation_config=gen_cfg,
            )
        elapsed = float(time.perf_counter() - t0)
        per_item_latency = elapsed / float(max(1, len(prompts)))

        stop_set = set(stop_token_ids)
        warning = self.precision_warning
        results: list[Stage1Generation] = []
        for idx in range(len(prompts)):
            gen_slice = out_ids[idx, prompt_padded_len:].tolist()
            decode_ids, gen_count, finish_reason = trim_generated_token_ids(
                gen_slice,
                stop_token_ids=stop_set,
                pad_token_id=pad_id,
                max_new_tokens=int(params.max_new_tokens),
            )
            raw_text = str(tokenizer.decode(decode_ids, skip_special_tokens=True)).strip()
            results.append(
                Stage1Generation(
                    raw_text=raw_text,
                    finish_reason=finish_reason,
                    generated_tokens=int(gen_count),
                    latency_s=per_item_latency,
                    backend_type="local_transformers",
                    model_id=self._model_id,
                    model_revision=self._model_revision,
                    quantization=self._quantization,
                    precision_warning=warning,
                )
            )
        return results

    async def generate_stage1_batch(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        """Generate one Stage 1 completion per prompt on local GPU off the event loop."""
        if not prompts:
            raise ValueError("prompts must be a non-empty sequence")
        prompt_list = list(prompts)
        for idx, prompt in enumerate(prompt_list):
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"prompts[{idx}] must be a non-empty string")
        return await asyncio.to_thread(self._generate_sync, prompt_list, params)

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        """Generate ``params.n_repeats`` Stage 1 completions for ``prompt``."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        generations = await self.generate_stage1_batch([prompt] * params.n_repeats, params)
        return [gen.raw_text for gen in generations]

    async def aclose(self) -> None:
        """Release loaded model/tokenizer references without importing PyTorch."""
        self._model = None
        self._tokenizer = None
        if (
            self._torch is not None
            and hasattr(self._torch, "cuda")
            and self._torch.cuda.is_initialized()
        ):
            self._torch.cuda.empty_cache()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()


__all__ = [
    "ATTN_LINEAR_NAMES",
    "BNB_SKIP_MODULES",
    "LocalTransformersBackend",
    "MLP_LINEAR_NAMES",
    "PLE_LINEAR_NAMES",
    "QUANT_TARGET_LINEAR_NAMES",
    "audit_quantized_model",
    "build_bnb_config_kwargs",
    "build_left_padded_batch",
    "build_precision_warning",
    "trim_generated_token_ids",
    "validate_pretokenized_prompt",
]
