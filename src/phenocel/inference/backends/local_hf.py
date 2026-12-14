"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.local_hf``."""

from phenocel.predictors.cellgemma.local_hf import (
    ATTN_LINEAR_NAMES,
    BNB_SKIP_MODULES,
    MLP_LINEAR_NAMES,
    PLE_LINEAR_NAMES,
    QUANT_TARGET_LINEAR_NAMES,
    LocalTransformersBackend,
    audit_quantized_model,
    build_bnb_config_kwargs,
    build_left_padded_batch,
    build_precision_warning,
    trim_generated_token_ids,
    validate_pretokenized_prompt,
)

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
