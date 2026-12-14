"""Deterministic, non-conversational prompt builder for google/cellgemma-e4b.

Strictly enforces the verified Gemma 4 turn wrapper, verbatim preamble,
mean-shift baseline ranking, modality serialization, and Stage 1 residual
token parsing without importing PyTorch or Transformers.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from decimal import Decimal
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import PerturbationSpec, PerturbationSpecV2

PerturbationSpecLike = PerturbationSpec | PerturbationSpecV2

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


def format_concentration_um(concentration_um: float) -> str:
    """Format a strictly positive finite micromolar concentration cleanly."""
    if isinstance(concentration_um, bool) or not math.isfinite(concentration_um):
        raise ValueError(f"concentration_um must be a finite number (got {concentration_um!r})")
    if concentration_um <= 0.0:
        raise ValueError(f"concentration_um must be strictly positive (got {concentration_um!r})")

    dec = Decimal(str(float(concentration_um)))
    formatted = format(dec, "f")
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{formatted} uM"


def compute_mean_shift_baseline(
    ctrl_expr: NDArray[Any],
    genes: Sequence[str],
    mean_delta_global: Mapping[str, float],
) -> NDArray[np.float32]:
    """Compute the mean-shift baseline ``max(0, ctrl_expr + mean_delta_global)``."""
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    if ctrl.ndim != 1:
        raise ValueError(f"ctrl_expr must be 1D (got shape {ctrl.shape})")
    if ctrl.shape[0] != len(genes):
        raise ValueError(
            f"ctrl_expr length ({ctrl.shape[0]}) must match genes length ({len(genes)})"
        )
    if not np.all(np.isfinite(ctrl)):
        raise ValueError("ctrl_expr must contain only finite values")

    normalized_deltas: dict[str, float] = {
        k.upper(): float(v) for k, v in mean_delta_global.items()
    }
    mean_vec = np.array([normalized_deltas[g.upper()] for g in genes], dtype=np.float32)
    if not np.all(np.isfinite(mean_vec)):
        raise ValueError("mean_delta_global values must be finite")
    baseline: NDArray[np.float32] = np.maximum(np.float32(0.0), ctrl + mean_vec)
    return baseline.astype(np.float32, copy=False)


def format_top_genes(expr: NDArray[Any], genes: Sequence[str], k: int = 1000) -> str:
    """Format the top-k strictly positive expressed genes in descending order."""
    arr = np.asarray(expr)
    if arr.ndim != 1:
        raise ValueError(f"expr must be 1D (got shape {arr.shape})")
    if arr.shape[0] != len(genes):
        raise ValueError(f"expr length ({arr.shape[0]}) must match genes length ({len(genes)})")
    if not np.all(np.isfinite(arr)):
        raise ValueError("expr must contain only finite values")
    if k < 1:
        raise ValueError(f"k must be >= 1 (got {k})")

    ranked = [genes[int(i)].upper() for i in np.argsort(arr)[::-1] if arr[int(i)] > 0]
    return " ".join(ranked[:k])


def _lookup_kg_sentence(gene_symbol: str, kg_sentences: Mapping[str, str] | None) -> str:
    """Resolve and validate a descriptive knowledge-graph sentence for a gene symbol."""
    if kg_sentences is None:
        raise ValueError(
            f"kg_sentences mapping is required to format perturbation for gene {gene_symbol!r}"
        )

    gene_upper = gene_symbol.upper()
    raw_sentence: str | None = None
    if gene_upper in kg_sentences:
        raw_sentence = kg_sentences[gene_upper]
    elif gene_symbol in kg_sentences:
        raw_sentence = kg_sentences[gene_symbol]
    else:
        for key, value in kg_sentences.items():
            if key.upper() == gene_upper:
                raw_sentence = value
                break

    if raw_sentence is None:
        raise KeyError(gene_upper)

    sentence = raw_sentence.strip()
    if not sentence:
        raise ValueError(f"kg_sentences entry for {gene_upper!r} must not be blank")
    if sentence.upper() == gene_upper:
        raise ValueError(
            f"kg_sentences entry for {gene_upper!r} must contain descriptive KG text, "
            "never a bare gene symbol"
        )
    return sentence


def format_perturbation_text(
    spec: PerturbationSpecLike,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Serialize a ``PerturbationSpec`` or ``PerturbationSpecV2`` into CellGemma text."""
    if spec.modality == "small_molecule":
        if spec.drug_name is None or spec.smiles is None or spec.concentration_um is None:
            raise ValueError(
                "small_molecule perturbation requires drug_name, smiles, and concentration_um"
            )
        return (
            f"Drug name: {spec.drug_name}\n"
            f"Drug SMILES: {spec.smiles}\n"
            f"Concentration: {format_concentration_um(spec.concentration_um)}"
        )

    if spec.modality == "crispr_knockdown":
        if spec.gene_symbol is None:
            raise ValueError("crispr_knockdown perturbation requires gene_symbol")
        sentence = _lookup_kg_sentence(spec.gene_symbol, kg_sentences)
        return f"Gene knockdown: {sentence}"

    if spec.modality == "cytokine":
        if spec.gene_symbol is None:
            raise ValueError("cytokine perturbation requires gene_symbol")
        gene = spec.gene_symbol.upper()
        sentence = _lookup_kg_sentence(gene, kg_sentences)
        if sentence.startswith(f"{gene}\n") or sentence.startswith(f"{gene} "):
            return sentence
        return f"{gene}\n{sentence}"

    if spec.modality == "clinical":
        if spec.treatment_name is None:
            raise ValueError("clinical perturbation requires treatment_name")
        return spec.treatment_name.strip()

    if spec.modality == "combinatorial":
        blocks = [
            format_perturbation_text(component, kg_sentences=kg_sentences)
            for component in spec.components
        ]
        return "\n".join(blocks)

    raise ValueError(f"Unsupported modality: {spec.modality!r}")


def wrap_gemma4_turn(prompt_body: str) -> str:
    """Wrap a CellGemma prompt body in the exact non-conversational Gemma 4 turn template."""
    for token in _FORBIDDEN_BODY_TOKENS:
        if token in prompt_body:
            raise ValueError(
                f"prompt_body must not contain forbidden Gemma 4 control token {token!r}"
            )
    return f"<bos><|turn>user\n{prompt_body}<turn|>\n<|turn>model\n"


def compute_prompt_sha256(prompt: str) -> str:
    """Return the deterministic 64-character lowercase hex SHA-256 of a UTF-8 prompt."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def parse_stage1_genes(
    text: str,
    gene_vocab: Mapping[str, int] | AbstractSet[str],
) -> tuple[list[str], list[str]]:
    """Parse ranked ``+GENE`` / ``-GENE`` Stage 1 tokens filtered to ``gene_vocab``."""
    valid_genes = {gene.upper() for gene in gene_vocab}
    tokens = text.split()
    up = [
        token[1:].upper()
        for token in tokens
        if len(token) > 1 and token.startswith("+") and token[1:].upper() in valid_genes
    ]
    down = [
        token[1:].upper()
        for token in tokens
        if len(token) > 1 and token.startswith("-") and token[1:].upper() in valid_genes
    ]
    return up, down


class PromptBuilder:
    """Deterministic builder for exact ``google/cellgemma-e4b`` Stage 1 prompts."""

    def __init__(self, kg_sentences: Mapping[str, str] | None = None) -> None:
        self._kg_sentences: dict[str, str] | None = (
            {k.upper(): v for k, v in kg_sentences.items()} if kg_sentences is not None else None
        )

    @property
    def kg_sentences(self) -> Mapping[str, str] | None:
        """Return the normalized knowledge-graph sentence lookup mapping, if provided."""
        return self._kg_sentences

    def build_body(
        self,
        spec: PerturbationSpecLike,
        genes: Sequence[str],
        ctrl_expr: NDArray[Any],
        baseline: NDArray[Any],
        *,
        top_k: int = 1000,
    ) -> str:
        """Build the unwrapped CellGemma prompt body ending in ``Target: ``."""
        perturbation_text = format_perturbation_text(spec, kg_sentences=self._kg_sentences)
        source_genes = format_top_genes(ctrl_expr, genes, k=top_k)
        baseline_genes = format_top_genes(baseline, genes, k=top_k)
        return (
            f"{PREAMBLE}\n\n"
            f"{perturbation_text}\n\n"
            f"Source: {source_genes}\n\n"
            f"Mean Global prediction: {baseline_genes}\n"
            "Target: "
        )

    def build_turn_prompt(
        self,
        spec: PerturbationSpecLike,
        genes: Sequence[str],
        ctrl_expr: NDArray[Any],
        baseline: NDArray[Any],
        *,
        top_k: int = 1000,
    ) -> str:
        """Build the full Gemma 4 non-conversational turn prompt."""
        body = self.build_body(spec, genes, ctrl_expr, baseline, top_k=top_k)
        return wrap_gemma4_turn(body)

    def build_with_hash(
        self,
        spec: PerturbationSpecLike,
        genes: Sequence[str],
        ctrl_expr: NDArray[Any],
        baseline: NDArray[Any],
        *,
        top_k: int = 1000,
    ) -> tuple[str, str]:
        """Build the full turn prompt together with its deterministic SHA-256 digest."""
        turn_prompt = self.build_turn_prompt(spec, genes, ctrl_expr, baseline, top_k=top_k)
        return turn_prompt, compute_prompt_sha256(turn_prompt)


__all__ = [
    "PREAMBLE",
    "PerturbationSpecLike",
    "PromptBuilder",
    "compute_mean_shift_baseline",
    "compute_prompt_sha256",
    "format_concentration_um",
    "format_perturbation_text",
    "format_top_genes",
    "parse_stage1_genes",
    "wrap_gemma4_turn",
]
