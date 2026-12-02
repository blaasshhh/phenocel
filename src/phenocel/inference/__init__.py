"""CellGemma Stage 1 prompt contract and pure-NumPy Stage 2 expression decoder.

This package MUST remain strictly Zero-PyTorch at module top level.
"""

from phenocel.inference.decoder_numpy import NumPyExpressionDecoder, apply_soft_clamp
from phenocel.inference.prompt_builder import (
    PREAMBLE,
    PromptBuilder,
    compute_mean_shift_baseline,
    compute_prompt_sha256,
    format_concentration_um,
    format_perturbation_text,
    format_top_genes,
    parse_stage1_genes,
    wrap_gemma4_turn,
)

__all__ = [
    "PREAMBLE",
    "NumPyExpressionDecoder",
    "PromptBuilder",
    "apply_soft_clamp",
    "compute_mean_shift_baseline",
    "compute_prompt_sha256",
    "format_concentration_um",
    "format_perturbation_text",
    "format_top_genes",
    "parse_stage1_genes",
    "wrap_gemma4_turn",
]
