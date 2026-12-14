"""Isolated Layer 3 ``CellGemmaPredictor`` implementing ``PerturbationPredictor``.

Enforces all empirically verified PhenoCel v0.2 contracts:
- ``EvidenceTier="virtual_cell_gpu"``, ``LicenseTier="commercial_safe"``, ``Apache-2.0``.
- Strict context/decoder allowlist with zero silent substitution (Tara rule).
- Stage-1-only mode for ``RPE1`` small-molecule perturbations (``stage2_status="not_measured"``,
  ``predicted_lfc=None``, ``measured_mask`` all-``False``; forbids transferring ``decoders/tahoe``).
- Verified ``V2-Gate-B3`` policy (``PASS_STRUCTURAL_GENUINE``) permitting anonymous /
  ``COMPOUND_001`` SMILES under ``domain_status="zero_shot_OOD"`` without claiming wet-lab
  equivalence.
- Mandatory Gates B & C empirical metadata and warnings (dual-drug unbenchmarked wet-lab,
  dual-CRISPRi ``linear_composition_only``, ``>= 5.0 uM`` ``acute_stress_z`` plateau).
- Decoupled Stage 1 Szalai proxy with ``viability_status="not_measured"`` and Tara
  ``severity="not_measured"`` on unanchored contexts (e.g., ``rpe1``).
- Calibrated ``QueryConfidence`` capped at ``"moderate"`` (never ``"high"`` in Layer 3).
"""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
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
    create_backend_from_env,
)
from phenocel.predictors.cellgemma.cache import InferenceCache, InferenceCacheEntry
from phenocel.predictors.cellgemma.local_hf import build_precision_warning
from phenocel.predictors.cellgemma.prompt_builder import (
    PromptBuilder,
    compute_mean_shift_baseline,
)
from phenocel.predictors.cellgemma.simulator import (
    SimulationContextAssets,
    aggregate_repeat_prompt_sha256,
    compute_decoupled_szalai_viability,
    load_simulation_assets,
    parse_and_dedup_stage1,
)
from phenocel.predictors.protocol import (
    PredictionArtifact,
    PredictionRequest,
    PredictorUnavailableError,
)
from phenocel.schemas import (
    BackendType,
    ContextId,
    DecoderName,
    EvidenceTier,
    LicenseTier,
    MeasurementStatus,
    Modality,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QuantizationType,
    QueryConfidence,
)

CELLGEMMA_PREDICTOR_ID: Final[str] = "cellgemma-e4b"
CELLGEMMA_EVIDENCE_TIER: Final[EvidenceTier] = "virtual_cell_gpu"
CELLGEMMA_LICENSE_TIER: Final[LicenseTier] = "commercial_safe"
CELLGEMMA_UPSTREAM_LICENSE: Final[str] = "Apache-2.0"

V2_GATE_B3_VERDICT: Final[str] = "PASS_STRUCTURAL_GENUINE"
HIGH_DOSE_PLATEAU_UM: Final[float] = 5.0
MIN_MODERATE_REPEATS: Final[int] = 3

_TAHOE_PACK_IDS: Final[frozenset[str]] = frozenset({"tahoe_solid", "tahoe_100m_full"})
_K562_PACK_IDS: Final[frozenset[str]] = frozenset({"k562_aligned", "replogle_k562", "k562"})
_RPE1_PACK_IDS: Final[frozenset[str]] = frozenset({"replogle_rpe1", "rpe1"})

_ANONYMOUS_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:COMPOUND[_-]?\d+|CPD[_-]?\d+|MOL[_-]?\d+|ANON[A-Z0-9_-]*|UNKNOWN[A-Z0-9_-]*|NOVEL[A-Z0-9_-]*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CellGemmaRoute:
    """Validated CellGemma context/decoder routing decision (zero silent substitution)."""

    context_key: str
    legacy_context_id: ContextId | None
    decoder_name: DecoderName | None
    stage1_only: bool
    cell_lines_scope: tuple[str, ...]


@dataclass(frozen=True)
class Stage1OnlyContextAssets:
    """Immutable control cells & metadata for Stage-1-only CellGemma simulation (e.g., RPE1)."""

    context_key: str
    native_genes: tuple[str, ...]
    output_genes: tuple[str, ...]
    control_cells: NDArray[np.float32]
    mean_delta_global: Mapping[str, float]
    kg_sentences: Mapping[str, str] | None = None
    baselines: NDArray[np.float32] | None = None
    acute_stress_ref: tuple[float, float] | None = None
    prolif_arrest_ref: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not self.context_key.strip():
            raise ValueError("context_key must be non-blank")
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


CellGemmaAssets = SimulationContextAssets | Stage1OnlyContextAssets
AssetsProvider = Callable[[CellGemmaRoute, PerturbationSpecV2], CellGemmaAssets]


def _iter_atomic_specs(spec: PerturbationSpecV2) -> tuple[PerturbationSpecV2, ...]:
    if spec.modality == "combinatorial":
        return tuple(spec.components)
    return (spec,)


def _spec_has_modality(spec: PerturbationSpecV2, modality: str) -> bool:
    return any(comp.modality == modality for comp in _iter_atomic_specs(spec))


def _spec_max_concentration_um(spec: PerturbationSpecV2) -> float | None:
    doses = [
        float(comp.concentration_um)
        for comp in _iter_atomic_specs(spec)
        if comp.concentration_um is not None
    ]
    return max(doses) if doses else None


def _spec_has_anonymous_drug_name(spec: PerturbationSpecV2) -> bool:
    for comp in _iter_atomic_specs(spec):
        if (
            comp.modality == "small_molecule"
            and comp.drug_name is not None
            and _ANONYMOUS_NAME_RE.match(comp.drug_name.strip())
        ):
            return True
    return False


def resolve_cellgemma_route(spec: PerturbationSpecV2) -> CellGemmaRoute:
    """Resolve explicit ``PerturbationSpecV2`` routing without silent context substitution."""
    pack_norm = spec.pack_id.strip().lower()
    cell_norm = spec.cell_line.strip().upper() if spec.cell_line is not None else None
    dec_norm = spec.decoder_name.strip().lower() if spec.decoder_name is not None else None

    uses_drug = _spec_has_modality(spec, "small_molecule")
    uses_crispr = _spec_has_modality(spec, "crispr_knockdown")

    if pack_norm in _TAHOE_PACK_IDS:
        if cell_norm is not None and cell_norm != "TAHOE_SOLID":
            raise ValueError(
                f"Cell-line-specific controls for cell_line={cell_norm!r} are not available in "
                f"CellGemma {spec.pack_id!r} (only pooled 'tahoe_solid' controls exist; "
                "Tara rule forbids silently substituting pooled controls for a specific cell line)."
            )
        if dec_norm not in (None, "tahoe"):
            raise ValueError(
                f"Unsupported decoder_name={spec.decoder_name!r} for {spec.pack_id!r}; "
                "only 'tahoe' is valid."
            )
        return CellGemmaRoute(
            context_key="tahoe_solid",
            legacy_context_id="tahoe_solid",
            decoder_name="tahoe",
            stage1_only=False,
            cell_lines_scope=("tahoe_solid",),
        )

    if pack_norm in _K562_PACK_IDS:
        if cell_norm is not None and cell_norm != "K562":
            raise ValueError(
                f"Incompatible cell_line={cell_norm!r} for K562 pack_id={spec.pack_id!r}."
            )
        if dec_norm is None:
            resolved_dec: DecoderName = "tahoe" if uses_drug else "k562"
        elif dec_norm == "tahoe":
            if uses_crispr and not uses_drug:
                raise ValueError(
                    "decoder_name='tahoe' is invalid for K562 CRISPRi (use decoder_name='k562' "
                    "to prevent 12142->1543 UMI scale mismatch)."
                )
            resolved_dec = "tahoe"
        elif dec_norm == "k562":
            if uses_drug and not uses_crispr:
                raise ValueError(
                    "decoder_name='k562' is invalid for K562 small-molecule perturbations "
                    "(use decoder_name='tahoe' for K562->Tahoe 12142->1543 UMI renormalization)."
                )
            resolved_dec = "k562"
        else:
            raise ValueError(
                f"Unsupported decoder_name={spec.decoder_name!r} for K562; "
                "expected 'tahoe' (small_molecule) or 'k562' (crispr_knockdown)."
            )
        return CellGemmaRoute(
            context_key="k562_aligned",
            legacy_context_id="k562_aligned",
            decoder_name=resolved_dec,
            stage1_only=False,
            cell_lines_scope=("K562",),
        )

    if pack_norm in _RPE1_PACK_IDS:
        if cell_norm is not None and cell_norm != "RPE1":
            raise ValueError(
                f"Incompatible cell_line={cell_norm!r} for RPE1 pack_id={spec.pack_id!r}."
            )
        if uses_drug:
            if dec_norm not in (None, "stage1_only"):
                raise ValueError(
                    f"Transferring Stage 2 decoder {spec.decoder_name!r} to RPE1 small-molecule "
                    "perturbations is forbidden (Gate B1-sec / Tara rule). Omit decoder_name "
                    "or set decoder_name='stage1_only' for experimental Stage-1-only mode."
                )
            return CellGemmaRoute(
                context_key="rpe1",
                legacy_context_id=None,
                decoder_name=None,
                stage1_only=True,
                cell_lines_scope=("RPE1",),
            )
        if dec_norm in (None, "stage1_only"):
            return CellGemmaRoute(
                context_key="rpe1",
                legacy_context_id=None,
                decoder_name=None,
                stage1_only=True,
                cell_lines_scope=("RPE1",),
            )
        raise ValueError(
            f"Unsupported decoder_name={spec.decoder_name!r} for RPE1; "
            "Stage 2 RPE1 decoding requires native RPE1 decoder assets or 'stage1_only'."
        )

    raise ValueError(
        f"Unsupported pack_id={spec.pack_id!r} for CellGemmaPredictor "
        "(Tara rule: silent substitution to 'tahoe_solid' is forbidden)."
    )


class CellGemmaPredictor:
    """Isolated Layer 3 ``google/cellgemma-e4b`` plugin implementing ``PerturbationPredictor``."""

    def __init__(
        self,
        backend: InferenceBackend | None = None,
        *,
        cache: InferenceCache | None = None,
        assets_dir: str | Path | None = None,
        offline: bool | None = None,
        assets_provider: AssetsProvider | None = None,
        default_sampling: SamplingParams | None = None,
    ) -> None:
        self._backend: InferenceBackend = (
            create_backend_from_env() if backend is None else backend
        )
        self._cache: InferenceCache | None = cache
        self._assets_dir: Path | None = Path(assets_dir) if assets_dir is not None else None
        self._offline: bool | None = offline
        self._assets_provider: AssetsProvider | None = assets_provider
        self._default_sampling: SamplingParams = (
            SamplingParams() if default_sampling is None else default_sampling
        )

    @property
    def predictor_id(self) -> str:
        return CELLGEMMA_PREDICTOR_ID

    @property
    def evidence_tier(self) -> EvidenceTier:
        return CELLGEMMA_EVIDENCE_TIER

    @property
    def license_tier(self) -> LicenseTier:
        return CELLGEMMA_LICENSE_TIER

    @property
    def upstream_license(self) -> str:
        return CELLGEMMA_UPSTREAM_LICENSE

    @property
    def backend(self) -> InferenceBackend:
        return self._backend

    @property
    def cache(self) -> InferenceCache | None:
        return self._cache

    def _resolve_sampling(self, request: PredictionRequest) -> SamplingParams:
        base = self._default_sampling
        return SamplingParams(
            temperature=base.temperature if request.temperature is None else request.temperature,
            top_p=base.top_p,
            top_k=base.top_k,
            max_new_tokens=(
                base.max_new_tokens
                if request.max_new_tokens is None
                else request.max_new_tokens
            ),
            n_repeats=base.n_repeats if request.n_repeats is None else request.n_repeats,
            seed=base.seed if request.seed is None else request.seed,
        )

    def _resolve_assets(
        self,
        route: CellGemmaRoute,
        spec: PerturbationSpecV2,
        n_repeats: int,
    ) -> CellGemmaAssets:
        if self._assets_provider is not None:
            return self._assets_provider(route, spec)

        if route.legacy_context_id is None or route.decoder_name is None:
            raise PredictorUnavailableError(
                f"Context {route.context_key!r} (stage1_only={route.stage1_only}) requires "
                "explicit Stage1OnlyContextAssets via assets_provider; tahoe_solid controls "
                "are never silently substituted."
            )

        needs_kg = _spec_has_modality(spec, "crispr_knockdown") or _spec_has_modality(
            spec, "cytokine"
        )
        asset_modality: Modality = "crispr_knockdown" if needs_kg else "small_molecule"
        return load_simulation_assets(
            route.legacy_context_id,
            route.decoder_name,
            modality=asset_modality,
            assets_dir=self._assets_dir,
            offline=self._offline,
            n_control_cells=n_repeats,
            model_id=self._backend.model_id,
            model_revision=self._backend.model_revision,
        )

    async def predict(self, request: PredictionRequest) -> PredictionArtifact:
        """Execute Stage 1 (cached) + optional Stage 2 pure-NumPy prediction."""
        spec = request.spec
        route = resolve_cellgemma_route(spec)
        sampling = self._resolve_sampling(request)
        n_repeats = sampling.n_repeats

        assets = self._resolve_assets(route, spec, n_repeats)
        if route.stage1_only:
            if not isinstance(assets, Stage1OnlyContextAssets):
                raise ValueError(
                    f"Stage-1-only route {route.context_key!r} requires Stage1OnlyContextAssets "
                    f"(got {type(assets).__name__}; Tara rule forbids feeding Stage 2 controls "
                    "into a Stage-1-only route)."
                )
            if assets.context_key != route.context_key:
                raise ValueError(
                    f"Stage1OnlyContextAssets.context_key ({assets.context_key!r}) does not match "
                    f"routed context ({route.context_key!r})"
                )
        else:
            if not isinstance(assets, SimulationContextAssets):
                raise ValueError(
                    f"Stage 2 route {route.context_key!r} requires SimulationContextAssets "
                    f"(got {type(assets).__name__})"
                )
            if (
                route.legacy_context_id is not None
                and assets.context_id != route.legacy_context_id
            ):
                raise ValueError(
                    f"Assets context_id ({assets.context_id!r}) does not match routed "
                    f"context ({route.legacy_context_id!r})"
                )
            if route.decoder_name is not None and assets.decoder_name != route.decoder_name:
                raise ValueError(
                    f"Assets decoder_name ({assets.decoder_name!r}) does not match routed "
                    f"decoder ({route.decoder_name!r})"
                )

        native_genes = assets.native_genes
        output_genes = assets.output_genes
        n_cells = int(assets.control_cells.shape[0])
        builder = PromptBuilder(kg_sentences=assets.kg_sentences)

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

        generations_by_rep: list[Stage1Generation | None] = [None] * n_repeats
        missed_indices: list[int] = []
        cache_hits = 0

        for rep_idx in range(n_repeats):
            cached_entry: InferenceCacheEntry | None = None
            if self._cache is not None and request.use_cache:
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
                if self._cache is not None and request.use_cache:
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

        native_vocab = frozenset(native_genes)
        output_col_map = {gene: idx for idx, gene in enumerate(output_genes)}
        n_native = len(native_genes)
        n_output = len(output_genes)

        is_stage1_only = route.stage1_only or isinstance(assets, Stage1OnlyContextAssets)
        w_sum: dict[int, float] = {}
        expr_accum = np.zeros(n_native, dtype=np.float64)
        lfc_accum = np.zeros(n_native, dtype=np.float64)
        repeat_stats: list[dict[str, int]] = []

        for rep_idx, gen in enumerate(resolved_gens):
            ctrl_r = ctrl_by_rep[rep_idx]
            base_r = base_by_rep[rep_idx]

            up_native, down_native, stats_r = parse_and_dedup_stage1(gen.raw_text, native_vocab)
            repeat_stats.append(stats_r)

            if not is_stage1_only and isinstance(assets, SimulationContextAssets):
                pred_expr_raw, _raw_lfc = assets.decoder.reconstruct(
                    (up_native, down_native),
                    native_genes,
                    ctrl_r,
                    base_r,
                )
                pred_expr_r = np.maximum(np.float32(0.0), pred_expr_raw)
                pred_lfc_r = (pred_expr_r - ctrl_r.astype(np.float32, copy=False)).astype(
                    np.float32
                )
                expr_accum += pred_expr_r.astype(np.float64)
                lfc_accum += pred_lfc_r.astype(np.float64)

            up_out = [g for g in up_native if g in output_col_map]
            down_out = [g for g in down_native if g in output_col_map]
            for rank, gene in enumerate(up_out, start=1):
                col = output_col_map[gene]
                w_sum[col] = w_sum.get(col, 0.0) + (1.0 / math.log2(rank + 1))
            for rank, gene in enumerate(down_out, start=1):
                col = output_col_map[gene]
                w_sum[col] = w_sum.get(col, 0.0) - (1.0 / math.log2(rank + 1))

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
        stage1_up = tuple(output_genes[col] for col in pos_cols)
        stage1_down = tuple(output_genes[col] for col in neg_cols)
        n_stage1_genes = int(np.count_nonzero(stage1_weights != 0.0))

        stage2_status: MeasurementStatus
        predicted_lfc: NDArray[np.float32] | None
        predicted_expr: NDArray[np.float32] | None
        measured_mask: NDArray[np.bool_]

        if is_stage1_only:
            stage2_status = "not_measured"
            predicted_lfc = None
            predicted_expr = None
            measured_mask = np.zeros(n_output, dtype=np.bool_)
        else:
            assert isinstance(assets, SimulationContextAssets)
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
            stage2_status = "measured"
            predicted_expr = mean_expr_out.astype(np.float32, copy=False)
            predicted_lfc = mean_lfc_out.astype(np.float32, copy=False)
            measured_mask = np.isfinite(predicted_lfc)

        acute_ref = (
            assets.acute_stress_ref if isinstance(assets, Stage1OnlyContextAssets) else None
        )
        prolif_ref = (
            assets.prolif_arrest_ref if isinstance(assets, Stage1OnlyContextAssets) else None
        )
        viability = compute_decoupled_szalai_viability(
            stage1_weights,
            output_genes,
            route.context_key,
            indication_context=request.indication_context,
            acute_stress_ref=acute_ref,
            prolif_arrest_ref=prolif_ref,
        )

        # Build empirical warnings & metadata (V2-Gate-B3, Gates B & C, Tara Stage-1-only).
        warnings: list[str] = []
        metadata: dict[str, Any] = {
            "stage2_status": stage2_status,
            "n_stage1_genes": n_stage1_genes,
            "context_key": route.context_key,
            "decoder_name": route.decoder_name,
            "prompt_sha256": aggregate_repeat_prompt_sha256(hashes_by_rep),
            "n_repeats": n_repeats,
            "repeat_stats": list(repeat_stats),
            "wet_lab_equivalent": False,
        }

        uses_drug = _spec_has_modality(spec, "small_molecule")
        uses_crispr = _spec_has_modality(spec, "crispr_knockdown")
        is_anon_drug = _spec_has_anonymous_drug_name(spec)
        # Anonymous SMILES / placeholder drug names cannot be in_distribution.
        effective_domain_status = "zero_shot_OOD" if is_anon_drug else request.domain_status

        if uses_drug and (effective_domain_status == "zero_shot_OOD" or is_anon_drug):
            metadata["v2_gate_b3_verdict"] = V2_GATE_B3_VERDICT
            metadata["anonymous_smiles_conditioning"] = bool(is_anon_drug)
            if is_anon_drug:
                warnings.append(
                    "Anonymous SMILES OOD prediction (V2-Gate-B3 PASS_STRUCTURAL_GENUINE): "
                    "structural SMILES conditioning verified, not wet-lab equivalent."
                )
            else:
                warnings.append(
                    "Virtual-cell OOD prediction (V2-Gate-B3 PASS_STRUCTURAL_GENUINE): "
                    "named zero-shot hypothesis, not wet-lab equivalent."
                )

        if is_stage1_only:
            warnings.append(
                "Stage-1-only mode (Tara): Stage 2 LFC is not_measured; top genes come "
                "from Stage 1 weights (decoders/tahoe is never transferred to RPE1 drugs)."
            )

        if spec.modality == "combinatorial":
            if uses_drug:
                metadata["wet_lab_combinatorial_ground_truth_benchmarked"] = False
                metadata["combinatorial_regime"] = "reproducible_nonadditive_model_residual"
                warnings.append(
                    "Dual-drug combinatorial prediction: wet-lab combinatorial ground truth "
                    "not benchmarked (reproducible model residual only)."
                )
            elif uses_crispr:
                metadata["combinatorial_regime"] = "linear_composition_only"
                warnings.append(
                    "Dual-CRISPRi combinatorial prediction: linear_composition_only regime "
                    "verified in Gate B2a."
                )

        max_dose = _spec_max_concentration_um(spec)
        if max_dose is not None and max_dose >= HIGH_DOSE_PLATEAU_UM:
            metadata["acute_stress_plateau_risk"] = True
            warnings.append(
                f"Dose >= {HIGH_DOSE_PLATEAU_UM:.1f} uM: acute_stress_z may plateau due to "
                "max_new_tokens=4096 saturation (Gate C)."
            )

        # Honest Layer 3 QueryConfidence calibration (never "high" on virtual_cell_gpu alone).
        confidence = _build_layer3_confidence(
            n_stage1_genes=n_stage1_genes,
            domain_status=effective_domain_status,
            stage2_status=stage2_status,
            n_repeats=n_repeats,
            spec=spec,
            uses_drug=uses_drug,
            uses_crispr=uses_crispr,
        )

        last_gen = resolved_gens[-1]
        eff_backend_type: BackendType = last_gen.backend_type
        eff_quantization: QuantizationType = last_gen.quantization
        raw_warning: str | None = last_gen.precision_warning or self._backend.precision_warning
        eff_precision_warning: str | None
        if eff_quantization in ("int8", "nf4"):
            if uses_crispr:
                eff_precision_warning = build_precision_warning(
                    eff_quantization, modality="crispr_knockdown"
                )
            else:
                eff_precision_warning = raw_warning or build_precision_warning(
                    eff_quantization, modality=spec.modality
                )
        else:
            eff_precision_warning = raw_warning

        provenance = ProvenanceBlockV2(
            pack_id=spec.pack_id,
            pack_version="virtual_cell_on_demand",
            evidence_tier=CELLGEMMA_EVIDENCE_TIER,
            license_tier=CELLGEMMA_LICENSE_TIER,
            upstream_license=CELLGEMMA_UPSTREAM_LICENSE,
            cell_lines_scope=list(route.cell_lines_scope),
            dose_um=max_dose,
            predictor_id=CELLGEMMA_PREDICTOR_ID,
            quantization=eff_quantization,
            precision_warning=eff_precision_warning,
            domain_status=effective_domain_status,
            scoring_method=(
                "cellgemma_stage1_only" if is_stage1_only else "cellgemma_stage1_stage2"
            ),
            indication_context=request.indication_context,
            air_gapped=(eff_backend_type != "remote_http"),
        )

        return PredictionArtifact(
            predictor_id=CELLGEMMA_PREDICTOR_ID,
            spec=spec,
            evidence_tier=CELLGEMMA_EVIDENCE_TIER,
            license_tier=CELLGEMMA_LICENSE_TIER,
            upstream_license=CELLGEMMA_UPSTREAM_LICENSE,
            domain_status=effective_domain_status,
            stage2_status=stage2_status,
            genes=output_genes,
            predicted_lfc=predicted_lfc,
            measured_mask=measured_mask,
            predicted_expr=predicted_expr,
            stage1_weights=stage1_weights,
            stage1_up=stage1_up,
            stage1_down=stage1_down,
            viability=viability,
            confidence=confidence,
            provenance=provenance,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            warnings=tuple(warnings),
            metadata=metadata,
        )

    async def aclose(self) -> None:
        """Close the underlying Stage 1 backend cleanly."""
        await self._backend.aclose()


def _build_layer3_confidence(
    *,
    n_stage1_genes: int,
    domain_status: str,
    stage2_status: MeasurementStatus,
    n_repeats: int,
    spec: PerturbationSpecV2,
    uses_drug: bool,
    uses_crispr: bool,
) -> QueryConfidence:
    if n_stage1_genes == 0:
        return QueryConfidence(
            status="abstain",
            reasons=["empty_stage1_generation"],
            advisory_note=(
                "All Stage 1 repeats produced 0 valid vocabulary genes; "
                "abstaining from virtual-cell interpretation."
            ),
        )

    low_reasons: list[str] = []
    if domain_status == "zero_shot_OOD":
        low_reasons.append("zero_shot_ood_virtual_cell")
    if stage2_status == "not_measured":
        low_reasons.append("stage1_only_no_stage2_decoder")
    if n_repeats < MIN_MODERATE_REPEATS:
        low_reasons.append("few_simulation_repeats")
    if spec.modality == "combinatorial":
        if uses_drug:
            low_reasons.append("combinatorial_unbenchmarked_wet_lab")
        elif uses_crispr:
            low_reasons.append("combinatorial_linear_composition_only")
        else:
            low_reasons.append("combinatorial_unbenchmarked_wet_lab")

    if low_reasons:
        return QueryConfidence(
            status="low",
            reasons=low_reasons,
            advisory_note=(
                "Low-confidence Layer 3 virtual-cell hypothesis; experimental "
                "wet-lab confirmation is required."
            ),
        )

    return QueryConfidence(
        status="moderate",
        reasons=["virtual_cell_gpu_ceiling"],
        advisory_note=(
            "Moderate-confidence in-distribution virtual-cell prediction "
            "(Layer 3 ceiling; experimental validation required)."
        ),
    )


__all__ = [
    "AssetsProvider",
    "CELLGEMMA_EVIDENCE_TIER",
    "CELLGEMMA_LICENSE_TIER",
    "CELLGEMMA_PREDICTOR_ID",
    "CELLGEMMA_UPSTREAM_LICENSE",
    "CellGemmaAssets",
    "CellGemmaPredictor",
    "CellGemmaRoute",
    "HIGH_DOSE_PLATEAU_UM",
    "MIN_MODERATE_REPEATS",
    "MODEL_ID",
    "MODEL_REVISION",
    "Stage1OnlyContextAssets",
    "V2_GATE_B3_VERDICT",
    "resolve_cellgemma_route",
]
