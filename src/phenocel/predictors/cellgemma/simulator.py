"""End-to-end forward perturbation simulator (Stage 1 cached backend + Stage 2 NumPy).

Strict DAG & Zero-PyTorch invariants:
- Imports ONLY stdlib, ``numpy``, ``phenocel.schemas``, and sibling modules in
  ``phenocel.predictors.cellgemma``.
- ``huggingface_hub`` is imported lazily inside ``_resolve_asset_file()`` ONLY
  when a required local asset is missing and offline mode is disabled.
- NEVER imports ``phenocel.index``, ``phenocel.scoring``, ``torch``,
  ``transformers``, ``pyarrow``, ``scipy``, ``fastmcp``, ``pandas``, or ``rdkit``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from phenocel.predictors.cellgemma.base import (
    MODEL_ID,
    MODEL_REVISION,
    InferenceBackend,
    SamplingParams,
    Stage1Generation,
)
from phenocel.predictors.cellgemma.cache import (
    InferenceCache,
    InferenceCacheEntry,
    default_cache_dir,
)
from phenocel.predictors.cellgemma.decoder_numpy import NumPyExpressionDecoder
from phenocel.predictors.cellgemma.local_hf import build_precision_warning
from phenocel.predictors.cellgemma.prompt_builder import PromptBuilder, compute_mean_shift_baseline
from phenocel.schemas import (
    BackendType,
    ContextId,
    DecoderName,
    DomainStatus,
    IndicationContext,
    Modality,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    QuantizationType,
    ToxicityAlert,
    ToxicitySeverity,
    ViabilityAssessment,
    ViabilitySeverity,
)

ENV_ASSETS_DIR: Final[str] = "PHENOCEL_ASSETS_DIR"
ENV_OFFLINE: Final[str] = "PHENOCEL_OFFLINE"
ENV_HF_HUB_OFFLINE: Final[str] = "HF_HUB_OFFLINE"

TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0

# Exact Szalai et al. (NAR 2019) stress/viability panel & verified v0.1 drug-anchored
# references from .cache/indices/v0.1/{tahoe_solid,k562_aligned}/manifest.json.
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
SZALAI_COSINE_EPS: Final[float] = 1e-12
SZALAI_STRESS_ALERT_Z: Final[float] = 2.0
SZALAI_STRESS_HIGH_Z: Final[float] = 3.0

SZALAI_REF_V01: Final[dict[ContextId, tuple[float, float]]] = {
    "tahoe_solid": (0.0020220474605226147, 0.004284252755619932),
    "k562_aligned": (0.01613983503176428, 0.013216127428351581),
}

# Verified 1:1 decoupled Szalai anchors from benchmarks/v2_gates_a_d_e.json (Gate D2 / V2-Gate-B3).
# Contexts without verified anchors (e.g. rpe1) MUST NOT reuse tahoe_solid scales silently.
SZALAI_DECOUPLED_REF_V01: Final[dict[str, dict[str, tuple[float, float]]]] = {
    "tahoe_solid": {
        "acute_stress_z": (0.0029547742063453994, 0.0048708705202651055),
        "prolif_arrest_z": (0.0, 0.008129247251587812),
    },
    "k562_aligned": {
        "acute_stress_z": (0.014502395851402181, 0.01458765907933937),
        "prolif_arrest_z": (0.006216624841376301, 0.009216777989824503),
    },
}

_SIGNED_GENE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[+-][A-Z0-9][A-Za-z0-9._-]*$")
_TRUTHY_ENV: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})


def parse_and_dedup_stage1(
    raw_text: str,
    valid_genes: AbstractSet[str] | Mapping[str, Any],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Parse Stage 1 ``+GENE``/``-GENE`` tokens with first-occurrence-wins across BOTH signs.

    Enforces 1:1 parity with ``scripts/build_index_modal.py:parse_and_dedup_stage1``:
    a single ``first_sign`` dictionary spans both ``+`` and ``-`` so
    ``set(up) & set(down) == set()`` is guaranteed before Stage 1 and Stage 2.
    """
    vocab_upper = {str(g).upper() for g in valid_genes}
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

    stats: dict[str, int] = {
        "n_total_tokens": len(tokens),
        "n_syntax_valid": n_syntax_valid,
        "n_vocab_valid": n_vocab_valid,
        "n_unique_up": len(up),
        "n_unique_down": len(down),
        "n_duplicate": n_duplicate,
        "n_sign_conflict": n_sign_conflict,
    }
    return up, down, stats


def compute_szalai_toxicity(
    stage1_weights: NDArray[Any],
    output_genes: Sequence[str],
    context_id: ContextId,
    *,
    ref_median: float | None = None,
    ref_scale: float | None = None,
) -> ToxicityAlert:
    """Compute exact Szalai cytotoxicity guardrail on Stage 1 consensus weights ``w_bar``.

    Maintains 1:1 mathematical parity with ``scripts/build_null_distributions.py``
    (``compute_szalai_guardrail``) and ``src/phenocel/scoring/guardrails.py``
    (``build_toxicity_alert``) without importing ``phenocel.scoring`` (preserving DAG).
    """
    w = np.asarray(stage1_weights, dtype=np.float64)
    g = len(output_genes)
    if w.ndim != 1 or w.shape[0] != g:
        raise ValueError(
            f"stage1_weights must be 1D of length {g} matching output_genes (got {w.shape})"
        )
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("stage1_weights must contain only finite values")

    if (ref_median is None) != (ref_scale is None):
        raise ValueError("ref_median and ref_scale must either both be provided or both be None")
    if ref_median is not None and ref_scale is not None:
        if (
            isinstance(ref_median, bool)
            or isinstance(ref_scale, bool)
            or not math.isfinite(float(ref_median))
            or not math.isfinite(float(ref_scale))
            or float(ref_scale) <= 0.0
        ):
            raise ValueError(
                f"Invalid Szalai reference parameters: median={ref_median!r}, scale={ref_scale!r}"
            )
        med = float(ref_median)
        scale = float(ref_scale)
    else:
        med, scale = SZALAI_REF_V01[context_id]

    gene_to_col = {gene.upper(): idx for idx, gene in enumerate(output_genes)}
    v_stress = np.zeros(g, dtype=np.float64)
    present_up: list[tuple[str, int]] = []
    present_down: list[tuple[str, int]] = []

    for gene in SZALAI_STRESS_UP:
        col = gene_to_col.get(gene)
        if col is not None:
            v_stress[col] = 1.0
            present_up.append((gene, col))

    for gene in SZALAI_PROLIF_DOWN:
        col = gene_to_col.get(gene)
        if col is not None:
            v_stress[col] = -1.0
            present_down.append((gene, col))

    norm_v = math.sqrt(float(len(SZALAI_STRESS_UP) + len(SZALAI_PROLIF_DOWN)))
    norm_w = float(np.linalg.norm(w))
    dot_val = float(np.dot(w, v_stress))
    raw_cos = float(np.clip(dot_val / (norm_w * norm_v + SZALAI_COSINE_EPS), -1.0, 1.0))
    score = float((raw_cos - med) / scale)

    triggered: list[str] = []
    for gene, col in present_up:
        if float(w[col]) > 0.0:
            triggered.append(f"+{gene}")
    for gene, col in present_down:
        if float(w[col]) < 0.0:
            triggered.append(f"-{gene}")

    marker_clause = f" Triggered Szalai markers: {', '.join(triggered)}." if triggered else ""

    severity: ToxicitySeverity
    if score <= SZALAI_STRESS_ALERT_Z:
        severity = "none"
        is_pan_toxic = False
        advisory_note = (
            f"No elevated viability/stress confounder detected "
            f"(viability_stress_score={score:.2f} <= {SZALAI_STRESS_ALERT_Z:.1f})."
        )
    elif score <= SZALAI_STRESS_HIGH_Z:
        severity = "moderate"
        is_pan_toxic = True
        advisory_note = (
            f"Moderate cellular stress/viability confounder alert "
            f"(viability_stress_score={score:.2f} in ({SZALAI_STRESS_ALERT_Z:.1f}, "
            f"{SZALAI_STRESS_HIGH_Z:.1f}]): connectivity may partially reflect nonspecific "
            f"stress or cell-cycle arrest; verify dose-response selectivity.{marker_clause}"
        )
    else:
        severity = "high"
        is_pan_toxic = True
        advisory_note = (
            f"High pan-toxic cytotoxicity confounder alert "
            f"(viability_stress_score={score:.2f} > {SZALAI_STRESS_HIGH_Z:.1f}): strong "
            f"apoptosis/ISR induction and proliferation arrest likely drive nonspecific "
            f"connectivity; experimental viability counter-screening is required.{marker_clause}"
        )

    return ToxicityAlert(
        viability_stress_score=score,
        severity=severity,
        is_pan_toxic_confounder=is_pan_toxic,
        stress_genes_triggered=triggered,
        advisory_note=advisory_note,
    )


def _validate_szalai_anchor_pair(
    pair: tuple[float, float],
    name: str,
) -> tuple[float, float]:
    med, scale = pair
    if (
        isinstance(med, bool)
        or isinstance(scale, bool)
        or not math.isfinite(float(med))
        or not math.isfinite(float(scale))
        or float(scale) <= 0.0
    ):
        raise ValueError(f"Invalid {name} anchor pair: median={med!r}, scale={scale!r}")
    return float(med), float(scale)


def compute_decoupled_szalai_viability(
    stage1_weights: NDArray[Any],
    output_genes: Sequence[str],
    context_key: str,
    *,
    indication_context: IndicationContext = "unspecified",
    acute_stress_ref: tuple[float, float] | None = None,
    prolif_arrest_ref: tuple[float, float] | None = None,
) -> ViabilityAssessment:
    """Compute decoupled Stage 1 Szalai proxy with Tara ``viability_status='not_measured'``.

    Matches ``scripts/run_v2_gate_b3_gpu.py:score_stage1_w_bar_decoupled_szalai`` 1:1:
    - ``acute_stress_z`` scores cosine similarity against ``+SZALAI_STRESS_UP`` only.
    - ``prolif_arrest_z`` scores cosine similarity against ``-SZALAI_PROLIF_DOWN`` only.
    - Contexts without verified reference anchors (e.g., ``rpe1``) emit strictly
      ``szalai_acute_stress_z=None``, ``szalai_prolif_arrest_z=None``, and
      ``severity='not_measured'`` unless explicit custom anchors are supplied.
    """
    w = np.asarray(stage1_weights, dtype=np.float64)
    g = len(output_genes)
    if w.ndim != 1 or w.shape[0] != g:
        raise ValueError(
            f"stage1_weights must be 1D of length {g} matching output_genes (got {w.shape})"
        )
    if not bool(np.all(np.isfinite(w))):
        raise ValueError("stage1_weights must contain only finite values")

    if (acute_stress_ref is None) != (prolif_arrest_ref is None):
        raise ValueError(
            "acute_stress_ref and prolif_arrest_ref must both be provided or both be None"
        )

    if acute_stress_ref is not None and prolif_arrest_ref is not None:
        acute_med, acute_scale = _validate_szalai_anchor_pair(acute_stress_ref, "acute_stress_ref")
        prolif_med, prolif_scale = _validate_szalai_anchor_pair(
            prolif_arrest_ref, "prolif_arrest_ref"
        )
    else:
        anchors = SZALAI_DECOUPLED_REF_V01.get(context_key)
        if anchors is None:
            return ViabilityAssessment(
                viability_status="not_measured",
                experimental_source=None,
                viability_score=None,
                selectivity_index=None,
                szalai_acute_stress_z=None,
                szalai_prolif_arrest_z=None,
                severity="not_measured",
                indication_context=indication_context,
                advisory_note=(
                    f"Experimental viability is not_measured in virtual-cell mode and no "
                    f"calibrated Stage 1 Szalai anchor exists for context {context_key!r} "
                    "(Tara rule: tahoe_solid scales are never silently reused)."
                ),
            )
        acute_med, acute_scale = anchors["acute_stress_z"]
        prolif_med, prolif_scale = anchors["prolif_arrest_z"]

    gene_to_col = {gene.upper(): idx for idx, gene in enumerate(output_genes)}
    norm_w = float(np.linalg.norm(w))

    dot_acute = sum(
        float(w[gene_to_col[gene]]) for gene in SZALAI_STRESS_UP if gene in gene_to_col
    )
    norm_acute = math.sqrt(float(len(SZALAI_STRESS_UP)))
    cos_acute = float(
        np.clip(dot_acute / (norm_w * norm_acute + SZALAI_COSINE_EPS), -1.0, 1.0)
    )
    acute_z = float((cos_acute - acute_med) / acute_scale)

    dot_prolif = -sum(
        float(w[gene_to_col[gene]]) for gene in SZALAI_PROLIF_DOWN if gene in gene_to_col
    )
    norm_prolif = math.sqrt(float(len(SZALAI_PROLIF_DOWN)))
    cos_prolif = float(
        np.clip(dot_prolif / (norm_w * norm_prolif + SZALAI_COSINE_EPS), -1.0, 1.0)
    )
    prolif_z = float((cos_prolif - prolif_med) / prolif_scale)

    peak_z = max(acute_z, prolif_z)
    severity: ViabilitySeverity
    if peak_z > SZALAI_STRESS_HIGH_Z:
        severity = "high"
    elif peak_z > SZALAI_STRESS_ALERT_Z:
        severity = "moderate"
    else:
        severity = "none"

    if indication_context == "oncology":
        advisory_note = (
            f"Experimental viability is not_measured (virtual_cell_gpu). Decoupled Stage 1 "
            f"Szalai proxy (acute_stress_z={acute_z:.2f}, prolif_arrest_z={prolif_z:.2f}) is "
            "informational only under oncology policy (anti-neoplastic candidates are retained)."
        )
    elif indication_context == "non_oncology":
        if severity in ("moderate", "high"):
            advisory_note = (
                f"Experimental viability is not_measured (virtual_cell_gpu). Elevated decoupled "
                f"Szalai stress proxy (acute_stress_z={acute_z:.2f}, "
                f"prolif_arrest_z={prolif_z:.2f}) under non_oncology policy: experimental "
                "viability counter-screening is required."
            )
        else:
            advisory_note = (
                f"Experimental viability is not_measured (virtual_cell_gpu). Decoupled Stage 1 "
                f"Szalai proxy shows no elevated stress alert (acute_stress_z={acute_z:.2f}, "
                f"prolif_arrest_z={prolif_z:.2f})."
            )
    else:
        advisory_note = (
            f"Experimental viability is not_measured (virtual_cell_gpu). Decoupled Stage 1 "
            f"Szalai proxy: acute_stress_z={acute_z:.2f}, prolif_arrest_z={prolif_z:.2f}."
        )

    return ViabilityAssessment(
        viability_status="not_measured",
        experimental_source=None,
        viability_score=None,
        selectivity_index=None,
        szalai_acute_stress_z=acute_z,
        szalai_prolif_arrest_z=prolif_z,
        severity=severity,
        indication_context=indication_context,
        advisory_note=advisory_note,
    )


def aggregate_repeat_prompt_sha256(repeat_hashes: Sequence[str]) -> str:
    """Compute canonical ``ProvenanceBlock.prompt_sha256`` across single or multiple repeats."""
    if not repeat_hashes:
        raise ValueError("repeat_hashes must be non-empty")
    if len(repeat_hashes) == 1:
        return str(repeat_hashes[0])
    joined = "\n".join(str(h) for h in repeat_hashes)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SimulationContextAssets:
    """Immutable in-memory control cells, Stage 2 decoder, and vocab projection."""

    context_id: ContextId
    decoder_name: DecoderName
    native_genes: tuple[str, ...]
    output_genes: tuple[str, ...]
    output_native_indices: NDArray[np.int64] | None
    control_cells: NDArray[np.float32]
    mean_delta_global: Mapping[str, float]
    decoder: NumPyExpressionDecoder
    kg_sentences: Mapping[str, str] | None = None
    szalai_ref_median: float | None = None
    szalai_ref_scale: float | None = None
    baselines: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        native_norm = tuple(str(g).strip().upper() for g in self.native_genes)
        output_norm = tuple(str(g).strip().upper() for g in self.output_genes)
        if not native_norm or any(not g for g in native_norm):
            raise ValueError("native_genes must be a non-empty sequence of non-blank symbols")
        if not output_norm or any(not g for g in output_norm):
            raise ValueError("output_genes must be a non-empty sequence of non-blank symbols")
        if len(set(native_norm)) != len(native_norm):
            raise ValueError("native_genes contains duplicate symbols")
        if len(set(output_norm)) != len(output_norm):
            raise ValueError("output_genes contains duplicate symbols")
        object.__setattr__(self, "native_genes", native_norm)
        object.__setattr__(self, "output_genes", output_norm)

        native_lookup = {gene: idx for idx, gene in enumerate(native_norm)}
        if self.output_native_indices is None:
            if output_norm != native_norm:
                missing = [g for g in output_norm if g not in native_lookup]
                if missing:
                    raise ValueError(
                        f"output_genes contains symbols absent from native_genes: {missing[:5]}"
                    )
                proj = np.asarray([native_lookup[g] for g in output_norm], dtype=np.int64)
                object.__setattr__(self, "output_native_indices", proj)
        else:
            proj_arr = np.asarray(self.output_native_indices, dtype=np.int64)
            if proj_arr.ndim != 1 or proj_arr.shape[0] != len(output_norm):
                raise ValueError(
                    f"output_native_indices shape {proj_arr.shape} != ({len(output_norm)},)"
                )
            if bool(np.any(proj_arr < 0)) or bool(np.any(proj_arr >= len(native_norm))):
                raise ValueError("output_native_indices contains out-of-bounds indices")
            for out_idx, nat_idx in enumerate(proj_arr.tolist()):
                if native_norm[nat_idx] != output_norm[out_idx]:
                    raise ValueError(
                        f"output_native_indices[{out_idx}]={nat_idx} maps to "
                        f"{native_norm[nat_idx]!r}, expected {output_norm[out_idx]!r}"
                    )
            object.__setattr__(self, "output_native_indices", proj_arr)

        ctrl_arr = np.asarray(self.control_cells, dtype=np.float32)
        if ctrl_arr.ndim != 2 or ctrl_arr.shape[0] < 1 or ctrl_arr.shape[1] != len(native_norm):
            raise ValueError(
                f"control_cells must have shape (N >= 1, {len(native_norm)}) "
                f"(got {ctrl_arr.shape})"
            )
        if not bool(np.all(np.isfinite(ctrl_arr))) or bool(np.any(ctrl_arr < np.float32(0.0))):
            raise ValueError("control_cells must contain finite non-negative values")
        object.__setattr__(self, "control_cells", ctrl_arr)

        if self.baselines is not None:
            base_arr = np.asarray(self.baselines, dtype=np.float32)
            if base_arr.shape != ctrl_arr.shape:
                raise ValueError(
                    f"baselines shape {base_arr.shape} must match control_cells {ctrl_arr.shape}"
                )
            if not bool(np.all(np.isfinite(base_arr))) or bool(np.any(base_arr < np.float32(0.0))):
                raise ValueError("baselines must contain finite non-negative values")
            object.__setattr__(self, "baselines", base_arr)

        if (self.szalai_ref_median is None) != (self.szalai_ref_scale is None):
            raise ValueError(
                "szalai_ref_median and szalai_ref_scale must both be set or both be None"
            )
        if (
            self.szalai_ref_median is not None
            and self.szalai_ref_scale is not None
            and (
                isinstance(self.szalai_ref_median, bool)
                or isinstance(self.szalai_ref_scale, bool)
                or not math.isfinite(float(self.szalai_ref_median))
                or not math.isfinite(float(self.szalai_ref_scale))
                or float(self.szalai_ref_scale) <= 0.0
            )
        ):
            raise ValueError("szalai_ref_median must be finite and szalai_ref_scale > 0")


@dataclass(frozen=True)
class SimulationResult:
    """Combined Stage 1 + Stage 2 simulation output aligned to ``output_genes``."""

    prediction: PerturbationPrediction
    stage1_weights: NDArray[np.float64]
    output_genes: tuple[str, ...]
    cache_hits: int
    cache_misses: int
    repeat_prompt_hashes: tuple[str, ...]
    repeat_stats: tuple[dict[str, int], ...]


def _spec_uses_crispr(spec: PerturbationSpec) -> bool:
    if spec.modality == "crispr_knockdown":
        return True
    if spec.modality == "combinatorial":
        return any(comp.modality == "crispr_knockdown" for comp in spec.components)
    return False


class ForwardSimulator:
    """Orchestrates cached Stage 1 generation and pure-NumPy Stage 2 reconstruction."""

    def __init__(
        self,
        backend: InferenceBackend,
        *,
        cache: InferenceCache | None = None,
    ) -> None:
        self._backend = backend
        self._cache = cache

    @property
    def backend(self) -> InferenceBackend:
        return self._backend

    @property
    def cache(self) -> InferenceCache | None:
        return self._cache

    async def simulate(
        self,
        spec: PerturbationSpec,
        assets: SimulationContextAssets,
        *,
        params: SamplingParams | None = None,
        use_cache: bool = True,
        domain_status: DomainStatus = "zero_shot_OOD",
        index_version: str | None = None,
    ) -> SimulationResult:
        """Run Stage 1 + Stage 2 forward simulation over ``params.n_repeats`` control cells."""
        if spec.context_id != assets.context_id:
            raise ValueError(
                f"PerturbationSpec.context_id ({spec.context_id!r}) must match "
                f"SimulationContextAssets.context_id ({assets.context_id!r})"
            )
        if spec.decoder_name != assets.decoder_name:
            raise ValueError(
                f"PerturbationSpec.decoder_name ({spec.decoder_name!r}) must match "
                f"SimulationContextAssets.decoder_name ({assets.decoder_name!r})"
            )

        sampling = SamplingParams() if params is None else params
        n_repeats = sampling.n_repeats
        n_cells = int(assets.control_cells.shape[0])

        builder = PromptBuilder(kg_sentences=assets.kg_sentences)
        native_genes = assets.native_genes
        output_genes = assets.output_genes

        ctrl_by_rep: list[NDArray[np.float32]] = []
        base_by_rep: list[NDArray[np.float32]] = []
        prompts_by_rep: list[str] = []
        hashes_by_rep: list[str] = []
        cache_keys_by_rep: list[str] = []

        for rep_idx in range(n_repeats):
            cell_idx = rep_idx % n_cells
            ctrl_r = assets.control_cells[cell_idx]
            if assets.baselines is not None:
                base_r = assets.baselines[cell_idx]
            else:
                base_r = compute_mean_shift_baseline(
                    ctrl_r, native_genes, assets.mean_delta_global
                )
            prompt_r, sha_r = builder.build_with_hash(spec, native_genes, ctrl_r, base_r)
            key_r = InferenceCache.make_key(
                model_id=self._backend.model_id,
                model_revision=self._backend.model_revision,
                quantization=self._backend.quantization,
                prompt=prompt_r,
                temperature=sampling.temperature,
                max_new_tokens=sampling.max_new_tokens,
                repeat_index=rep_idx,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                seed=sampling.seed,
            )
            ctrl_by_rep.append(ctrl_r)
            base_by_rep.append(base_r)
            prompts_by_rep.append(prompt_r)
            hashes_by_rep.append(sha_r)
            cache_keys_by_rep.append(key_r)

        # Resolve cache hits before touching the backend.
        generations_by_rep: list[Stage1Generation | None] = [None] * n_repeats
        missed_indices: list[int] = []
        cache_hits = 0

        for rep_idx in range(n_repeats):
            cached_entry: InferenceCacheEntry | None = None
            if self._cache is not None and use_cache:
                cached_entry = self._cache.get(cache_keys_by_rep[rep_idx])
            if cached_entry is not None:
                cache_hits += 1
                generations_by_rep[rep_idx] = Stage1Generation(
                    raw_text=cached_entry.raw_text,
                    finish_reason=cached_entry.finish_reason,
                    generated_tokens=cached_entry.generated_tokens,
                    latency_s=cached_entry.latency_s,
                    backend_type=cached_entry.backend_type,
                    model_id=cached_entry.model_id,
                    model_revision=cached_entry.model_revision,
                    quantization=cached_entry.quantization,
                    precision_warning=cached_entry.precision_warning,
                )
            else:
                missed_indices.append(rep_idx)

        cache_misses = len(missed_indices)
        if missed_indices:
            single_params = SamplingParams(
                temperature=sampling.temperature,
                top_p=sampling.top_p,
                top_k=sampling.top_k,
                max_new_tokens=sampling.max_new_tokens,
                n_repeats=1,
                seed=sampling.seed,
            )
            missed_prompts = [prompts_by_rep[idx] for idx in missed_indices]

            batch_fn = getattr(self._backend, "generate_stage1_batch", None)
            new_generations: list[Stage1Generation]
            if callable(batch_fn):
                typed_batch_fn = cast(
                    Callable[[Sequence[str], SamplingParams], Awaitable[list[Stage1Generation]]],
                    batch_fn,
                )
                new_generations = await typed_batch_fn(missed_prompts, single_params)
                if len(new_generations) != len(missed_prompts):
                    raise RuntimeError(
                        f"Backend generate_stage1_batch returned {len(new_generations)} items, "
                        f"expected {len(missed_prompts)}"
                    )
            else:
                new_generations = []
                for prompt_r in missed_prompts:
                    outs = await self._backend.generate_stage1(prompt_r, single_params)
                    if len(outs) != 1:
                        raise RuntimeError(
                            f"Backend generate_stage1 returned {len(outs)} outputs for n_repeats=1"
                        )
                    new_generations.append(
                        Stage1Generation(
                            raw_text=outs[0],
                            finish_reason="eos",
                            generated_tokens=None,
                            latency_s=None,
                            backend_type=self._backend.backend_type,
                            model_id=self._backend.model_id,
                            model_revision=self._backend.model_revision,
                            quantization=self._backend.quantization,
                            precision_warning=self._backend.precision_warning,
                        )
                    )

            for rep_idx, gen in zip(missed_indices, new_generations, strict=True):
                generations_by_rep[rep_idx] = gen
                if self._cache is not None and use_cache:
                    entry_key = InferenceCache.make_key(
                        model_id=gen.model_id,
                        model_revision=gen.model_revision,
                        quantization=gen.quantization,
                        prompt=prompts_by_rep[rep_idx],
                        temperature=sampling.temperature,
                        max_new_tokens=sampling.max_new_tokens,
                        repeat_index=rep_idx,
                        top_p=sampling.top_p,
                        top_k=sampling.top_k,
                        seed=sampling.seed,
                    )
                    self._cache.set(
                        InferenceCacheEntry(
                            cache_key=entry_key,
                            model_id=gen.model_id,
                            model_revision=gen.model_revision,
                            quantization=gen.quantization,
                            prompt_sha256=hashes_by_rep[rep_idx],
                            repeat_index=rep_idx,
                            temperature=sampling.temperature,
                            max_new_tokens=sampling.max_new_tokens,
                            raw_text=gen.raw_text,
                            finish_reason=gen.finish_reason,
                            generated_tokens=gen.generated_tokens,
                            latency_s=gen.latency_s,
                            backend_type=gen.backend_type,
                            precision_warning=gen.precision_warning,
                        )
                    )

        resolved_gens: list[Stage1Generation] = []
        for rep_idx, maybe_gen in enumerate(generations_by_rep):
            if maybe_gen is None:
                raise RuntimeError(f"Missing Stage 1 generation for repeat {rep_idx}")
            resolved_gens.append(maybe_gen)

        # Stage 1 deduplication & native-first Stage 2 reconstruction (1:1 with build_index_modal).
        native_vocab = frozenset(native_genes)
        output_col_map = {gene: idx for idx, gene in enumerate(output_genes)}
        n_native = len(native_genes)
        n_output = len(output_genes)

        w_sum: dict[int, float] = {}
        expr_accum = np.zeros(n_native, dtype=np.float64)
        lfc_accum = np.zeros(n_native, dtype=np.float64)
        repeat_stats: list[dict[str, int]] = []

        for rep_idx, gen in enumerate(resolved_gens):
            ctrl_r = ctrl_by_rep[rep_idx]
            base_r = base_by_rep[rep_idx]

            up_native, down_native, stats_r = parse_and_dedup_stage1(gen.raw_text, native_vocab)
            repeat_stats.append(stats_r)

            # Reconstruct Stage 2 on native vocabulary BEFORE projection to output_genes.
            pred_expr_raw, _raw_lfc = assets.decoder.reconstruct(
                (up_native, down_native),
                native_genes,
                ctrl_r,
                base_r,
            )
            # Defensive float32 non-negative clamp (eliminates -1.455e-11 1-ULP artifact).
            pred_expr_r = np.maximum(np.float32(0.0), pred_expr_raw)
            pred_lfc_r = (pred_expr_r - ctrl_r.astype(np.float32, copy=False)).astype(np.float32)

            expr_accum += pred_expr_r.astype(np.float64)
            lfc_accum += pred_lfc_r.astype(np.float64)

            # Filter deduplicated lists to output_genes BEFORE computing compact reciprocal ranks.
            up_out = [g for g in up_native if g in output_col_map]
            down_out = [g for g in down_native if g in output_col_map]
            for rank, gene in enumerate(up_out, start=1):
                col = output_col_map[gene]
                w_sum[col] = w_sum.get(col, 0.0) + (1.0 / math.log2(rank + 1))
            for rank, gene in enumerate(down_out, start=1):
                col = output_col_map[gene]
                w_sum[col] = w_sum.get(col, 0.0) - (1.0 / math.log2(rank + 1))

        mean_expr_native = np.maximum(0.0, expr_accum / float(n_repeats))
        mean_lfc_native = lfc_accum / float(n_repeats)

        if assets.output_native_indices is not None:
            mean_expr_out = mean_expr_native[assets.output_native_indices]
            mean_lfc_out = mean_lfc_native[assets.output_native_indices]
        else:
            mean_expr_out = mean_expr_native
            mean_lfc_out = mean_lfc_native

        if not bool(np.all(np.isfinite(mean_expr_out))) or not bool(
            np.all(np.isfinite(mean_lfc_out))
        ):
            raise ValueError("Non-finite Stage 2 prediction values encountered")

        stage1_weights = np.zeros(n_output, dtype=np.float64)
        for col, total_w in w_sum.items():
            val = total_w / float(n_repeats)
            if val != 0.0:
                stage1_weights[col] = val
        stage1_weights.flags.writeable = False

        pos_cols = [col for col in range(n_output) if float(stage1_weights[col]) > 0.0]
        pos_cols.sort(key=lambda col: (-float(stage1_weights[col]), col))
        neg_cols = [col for col in range(n_output) if float(stage1_weights[col]) < 0.0]
        neg_cols.sort(key=lambda col: (float(stage1_weights[col]), col))

        stage1_up = [output_genes[col] for col in pos_cols]
        stage1_down = [output_genes[col] for col in neg_cols]

        toxicity = compute_szalai_toxicity(
            stage1_weights,
            output_genes,
            spec.context_id,
            ref_median=assets.szalai_ref_median,
            ref_scale=assets.szalai_ref_scale,
        )

        # Provenance metadata resolution (consistent with cached or live generation).
        last_gen = resolved_gens[-1]
        eff_model_id: str = last_gen.model_id
        eff_model_revision: str = last_gen.model_revision
        eff_backend_type: BackendType = last_gen.backend_type
        eff_quantization: QuantizationType = last_gen.quantization
        raw_warning: str | None = last_gen.precision_warning or self._backend.precision_warning

        eff_precision_warning: str | None
        if eff_quantization in ("int8", "nf4"):
            if _spec_uses_crispr(spec):
                eff_precision_warning = build_precision_warning(
                    eff_quantization, modality="crispr_knockdown"
                )
            else:
                eff_precision_warning = raw_warning or build_precision_warning(
                    eff_quantization, modality=spec.modality
                )
        else:
            eff_precision_warning = raw_warning

        prompt_sha256 = aggregate_repeat_prompt_sha256(hashes_by_rep)
        provenance = ProvenanceBlock(
            model_id=eff_model_id,
            model_revision=eff_model_revision,
            context_id=spec.context_id,
            decoder_name=spec.decoder_name,
            backend_type=eff_backend_type,
            quantization=eff_quantization,
            precision_warning=eff_precision_warning,
            domain_status=domain_status,
            prompt_sha256=prompt_sha256,
            index_version=index_version,
            concentration_um=spec.concentration_um,
            n_repeats=n_repeats,
            cache_hit=(cache_hits == n_repeats),
        )

        prediction = PerturbationPrediction(
            spec=spec,
            stage1_up=stage1_up,
            stage1_down=stage1_down,
            genes=list(output_genes),
            predicted_lfc=[float(x) for x in mean_lfc_out.tolist()],
            predicted_expr=[float(x) for x in mean_expr_out.tolist()],
            n_repeats=n_repeats,
            provenance=provenance,
            toxicity=toxicity,
        )

        return SimulationResult(
            prediction=prediction,
            stage1_weights=stage1_weights,
            output_genes=output_genes,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            repeat_prompt_hashes=tuple(hashes_by_rep),
            repeat_stats=tuple(repeat_stats),
        )


def _is_offline_env() -> bool:
    for var_name in (ENV_OFFLINE, ENV_HF_HUB_OFFLINE):
        if os.environ.get(var_name, "").strip().lower() in _TRUTHY_ENV:
            return True
    return False


def default_assets_dir() -> Path:
    """Resolve default CellGemma assets directory honoring ``PHENOCEL_ASSETS_DIR``."""
    env_dir = os.environ.get(ENV_ASSETS_DIR, "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return default_cache_dir() / "cellgemma_assets"


def _resolve_asset_file(
    rel_path: str,
    *,
    assets_root: Path,
    offline: bool,
    model_id: str,
    model_revision: str,
) -> Path:
    local_candidate = assets_root / rel_path
    if local_candidate.is_file():
        return local_candidate
    if offline:
        raise FileNotFoundError(
            f"Required CellGemma asset {rel_path!r} not found at {local_candidate} "
            "while offline mode is active. Set PHENOCEL_ASSETS_DIR or provide assets_dir."
        )
    hf_hub = importlib.import_module("huggingface_hub")
    downloaded = hf_hub.hf_hub_download(
        repo_id=model_id,
        filename=rel_path,
        revision=model_revision,
    )
    return Path(str(downloaded))


def _parse_controls_dataset(
    payload: Mapping[str, Any],
    dataset: str,
    *,
    n_control_cells: int | None,
) -> tuple[tuple[str, ...], NDArray[np.float32]]:
    if dataset not in payload:
        raise KeyError(f"Dataset {dataset!r} not found in controls_sample.json")
    entry = payload[dataset]
    if not isinstance(entry, Mapping) or "genes" not in entry or "cells" not in entry:
        raise ValueError(f"Dataset {dataset!r} in controls_sample.json must have 'genes' & 'cells'")

    raw_genes = entry["genes"]
    genes = tuple(str(g).strip().upper() for g in raw_genes)
    if not genes or any(not g for g in genes) or len(set(genes)) != len(genes):
        raise ValueError(f"Dataset {dataset!r} contains invalid or duplicate gene symbols")

    raw_cells = entry["cells"]
    if not isinstance(raw_cells, Sequence) or isinstance(raw_cells, (str, bytes)) or not raw_cells:
        raise ValueError(f"Dataset {dataset!r} in controls_sample.json has empty 'cells'")

    total_cells = len(raw_cells)
    if n_control_cells is None:
        take = total_cells
    else:
        if (
            isinstance(n_control_cells, bool)
            or not isinstance(n_control_cells, int)
            or n_control_cells < 1
            or n_control_cells > total_cells
        ):
            raise ValueError(
                f"n_control_cells must satisfy 1 <= n_control_cells <= {total_cells} "
                f"(got {n_control_cells!r})"
            )
        take = n_control_cells

    mat = np.empty((take, len(genes)), dtype=np.float32)
    for idx in range(take):
        cell = raw_cells[idx]
        raw_expr = cell["expression"] if isinstance(cell, Mapping) else cell
        vec = np.asarray(raw_expr, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] != len(genes):
            raise ValueError(
                f"{dataset}.cells[{idx}] length {vec.shape} != gene vocab size {len(genes)}"
            )
        if not bool(np.all(np.isfinite(vec))) or bool(np.any(vec < 0.0)):
            raise ValueError(f"{dataset}.cells[{idx}] contains non-finite or negative values")
        mat[idx] = vec.astype(np.float32)
    return genes, mat


def _renormalize_k562_to_tahoe_pure(
    k562_mat: NDArray[np.float32],
    k562_shared_idx: NDArray[np.int64],
    tahoe_shared_idx: NDArray[np.int64],
    n_tahoe_genes: int,
    *,
    target_umi: float = TAHOE_TARGET_UMI,
) -> NDArray[np.float32]:
    """Pure-NumPy ``expm1 -> scale 1543.0 -> log1p`` in ``float64 -> float32`` (DAG-safe)."""
    umi_mat = np.expm1(k562_mat[:, k562_shared_idx].astype(np.float64))
    umi_sums = umi_mat.sum(axis=1, keepdims=True)
    if not bool(np.all(np.isfinite(umi_sums))) or bool(np.any(umi_sums <= 0.0)):
        raise ValueError("Shared-gene UMI sum must be finite and strictly positive for all cells")
    umi_scaled = umi_mat * (float(target_umi) / umi_sums)
    out = np.zeros((k562_mat.shape[0], n_tahoe_genes), dtype=np.float32)
    out[:, tahoe_shared_idx] = np.log1p(umi_scaled).astype(np.float32)
    if not bool(np.all(np.isfinite(out))) or bool(np.any(out < np.float32(0.0))):
        raise ValueError("Renormalized K562->Tahoe control matrix contains invalid values")
    return out


def load_simulation_assets(
    context_id: ContextId,
    decoder_name: DecoderName,
    *,
    modality: Modality | None = None,
    assets_dir: str | Path | None = None,
    offline: bool | None = None,
    n_control_cells: int | None = 5,
    szalai_ref_median: float | None = None,
    szalai_ref_scale: float | None = None,
    model_id: str = MODEL_ID,
    model_revision: str = MODEL_REVISION,
) -> SimulationContextAssets:
    """Lazily load controls, Stage 2 NumPy decoder, mean deltas, and optional KG sentences.

    For ``context_id == "k562_aligned"`` with ``decoder_name == "tahoe"`` (small molecules),
    executes exact ``expm1 -> scale 1543.0 -> log1p`` renormalization in pure NumPy over
    the ``shared_18127`` gene intersection without importing ``phenocel.index``.
    """
    supported_pairs = {
        ("tahoe_solid", "tahoe"),
        ("k562_aligned", "tahoe"),
        ("k562_aligned", "k562"),
    }
    if (context_id, decoder_name) not in supported_pairs:
        allowed_str = ", ".join(f"({c!r}, {d!r})" for c, d in sorted(supported_pairs))
        raise ValueError(
            f"Unsupported (context_id, decoder_name)=({context_id!r}, {decoder_name!r}); "
            f"to prevent UMI scale mismatches, expected one of: {allowed_str}"
        )

    assets_root = default_assets_dir() if assets_dir is None else Path(assets_dir)
    is_offline = _is_offline_env() if offline is None else bool(offline)

    controls_path = _resolve_asset_file(
        "controls_sample.json",
        assets_root=assets_root,
        offline=is_offline,
        model_id=model_id,
        model_revision=model_revision,
    )
    controls_payload = json.loads(controls_path.read_text(encoding="utf-8"))
    if not isinstance(controls_payload, Mapping):
        raise ValueError("controls_sample.json must decode to a JSON object")

    native_genes: tuple[str, ...]
    output_genes: tuple[str, ...]
    output_native_indices: NDArray[np.int64] | None
    control_cells: NDArray[np.float32]

    if context_id == "tahoe_solid":
        tahoe_genes, tahoe_mat = _parse_controls_dataset(
            controls_payload, "tahoe", n_control_cells=n_control_cells
        )
        native_genes = tahoe_genes
        output_genes = tahoe_genes
        output_native_indices = None
        control_cells = tahoe_mat
    elif context_id == "k562_aligned":
        k562_genes, k562_mat = _parse_controls_dataset(
            controls_payload, "k562", n_control_cells=n_control_cells
        )
        # Parse tahoe gene list without reading all tahoe cells if unnecessary.
        if "tahoe" not in controls_payload or not isinstance(controls_payload["tahoe"], Mapping):
            raise KeyError("Dataset 'tahoe' not found in controls_sample.json")
        tahoe_genes = tuple(str(g).strip().upper() for g in controls_payload["tahoe"]["genes"])
        if not tahoe_genes or any(not g for g in tahoe_genes) or len(set(tahoe_genes)) != len(
            tahoe_genes
        ):
            raise ValueError("Dataset 'tahoe' contains invalid or duplicate gene symbols")

        tahoe_lookup = {gene: idx for idx, gene in enumerate(tahoe_genes)}
        shared_genes: list[str] = []
        k562_shared_idx_list: list[int] = []
        tahoe_shared_idx_list: list[int] = []
        for k_idx, gene in enumerate(k562_genes):
            t_idx = tahoe_lookup.get(gene)
            if t_idx is not None:
                shared_genes.append(gene)
                k562_shared_idx_list.append(k_idx)
                tahoe_shared_idx_list.append(t_idx)
        if not shared_genes:
            raise ValueError("k562 and tahoe share zero overlapping genes in controls_sample.json")

        k562_shared_idx = np.asarray(k562_shared_idx_list, dtype=np.int64)
        tahoe_shared_idx = np.asarray(tahoe_shared_idx_list, dtype=np.int64)
        output_genes = tuple(shared_genes)

        if decoder_name == "tahoe":
            control_cells = _renormalize_k562_to_tahoe_pure(
                k562_mat,
                k562_shared_idx,
                tahoe_shared_idx,
                len(tahoe_genes),
                target_umi=TAHOE_TARGET_UMI,
            )
            native_genes = tahoe_genes
            output_native_indices = tahoe_shared_idx
        elif decoder_name == "k562":
            control_cells = k562_mat
            native_genes = k562_genes
            output_native_indices = k562_shared_idx
        else:
            raise ValueError(
                f"Unsupported decoder_name {decoder_name!r} for context_id='k562_aligned'"
            )
    else:
        raise ValueError(f"Unsupported context_id {context_id!r}")

    cfg_path = _resolve_asset_file(
        f"decoders/{decoder_name}/config.json",
        assets_root=assets_root,
        offline=is_offline,
        model_id=model_id,
        model_revision=model_revision,
    )
    wt_path = _resolve_asset_file(
        f"decoders/{decoder_name}/model.safetensors",
        assets_root=assets_root,
        offline=is_offline,
        model_id=model_id,
        model_revision=model_revision,
    )
    md_path = _resolve_asset_file(
        f"decoders/{decoder_name}/mean_delta_global.json",
        assets_root=assets_root,
        offline=is_offline,
        model_id=model_id,
        model_revision=model_revision,
    )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    decoder = NumPyExpressionDecoder.from_safetensors(
        wt_path,
        input_dim=int(cfg["input_dim"]),
        hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
    )
    raw_mean_delta = json.loads(md_path.read_text(encoding="utf-8"))
    if not isinstance(raw_mean_delta, Mapping):
        raise ValueError(f"decoders/{decoder_name}/mean_delta_global.json must be a JSON object")
    mean_delta_global: dict[str, float] = {
        str(k).upper(): float(v) for k, v in raw_mean_delta.items()
    }

    kg_sentences: dict[str, str] | None = None
    needs_kg = modality in ("crispr_knockdown", "cytokine", "combinatorial")
    if needs_kg:
        kg_path = _resolve_asset_file(
            "kg_sentences.json",
            assets_root=assets_root,
            offline=is_offline,
            model_id=model_id,
            model_revision=model_revision,
        )
        raw_kg = json.loads(kg_path.read_text(encoding="utf-8"))
        if not isinstance(raw_kg, Mapping):
            raise ValueError("kg_sentences.json must decode to a JSON object")
        kg_sentences = {str(k).upper(): str(v) for k, v in raw_kg.items()}

    baselines = np.stack(
        [
            compute_mean_shift_baseline(control_cells[idx], native_genes, mean_delta_global)
            for idx in range(control_cells.shape[0])
        ],
        axis=0,
    ).astype(np.float32, copy=False)

    return SimulationContextAssets(
        context_id=context_id,
        decoder_name=decoder_name,
        native_genes=native_genes,
        output_genes=output_genes,
        output_native_indices=output_native_indices,
        control_cells=control_cells,
        mean_delta_global=mean_delta_global,
        decoder=decoder,
        kg_sentences=kg_sentences,
        szalai_ref_median=szalai_ref_median,
        szalai_ref_scale=szalai_ref_scale,
        baselines=baselines,
    )


__all__ = [
    "ENV_ASSETS_DIR",
    "ENV_HF_HUB_OFFLINE",
    "ENV_OFFLINE",
    "ForwardSimulator",
    "K562_NATIVE_UMI",
    "SZALAI_COSINE_EPS",
    "SZALAI_DECOUPLED_REF_V01",
    "SZALAI_PROLIF_DOWN",
    "SZALAI_REF_V01",
    "SZALAI_STRESS_ALERT_Z",
    "SZALAI_STRESS_HIGH_Z",
    "SZALAI_STRESS_UP",
    "SimulationContextAssets",
    "SimulationResult",
    "TAHOE_TARGET_UMI",
    "aggregate_repeat_prompt_sha256",
    "compute_decoupled_szalai_viability",
    "compute_szalai_toxicity",
    "default_assets_dir",
    "load_simulation_assets",
    "parse_and_dedup_stage1",
]
