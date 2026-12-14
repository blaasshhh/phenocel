"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.decoder_numpy``."""

from phenocel.predictors.cellgemma.decoder_numpy import NumPyExpressionDecoder, apply_soft_clamp

__all__ = [
    "NumPyExpressionDecoder",
    "apply_soft_clamp",
]
