"""Backward-compatibility re-export shim for ``phenocel.predictors.cellgemma.prompt_builder``."""

from phenocel.predictors.cellgemma.prompt_builder import (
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
    "PromptBuilder",
    "compute_mean_shift_baseline",
    "compute_prompt_sha256",
    "format_concentration_um",
    "format_perturbation_text",
    "format_top_genes",
    "parse_stage1_genes",
    "wrap_gemma4_turn",
]
