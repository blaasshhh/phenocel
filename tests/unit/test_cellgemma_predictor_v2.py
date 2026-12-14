"""Unit tests for CellGemmaPredictor v2: V2-Gate-B3, Gates B/C, Tara RPE1, Szalai, and shim."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

import phenocel.inference as legacy_inference
import phenocel.predictors.cellgemma as cellgemma_pkg
from phenocel.predictors import (
    CELLGEMMA_PREDICTOR_ID,
    CellGemmaPredictor,
    CellGemmaRoute,
    PerturbationPredictor,
    PredictionRequest,
    PredictorUnavailableError,
    Stage1OnlyContextAssets,
    resolve_cellgemma_route,
)
from phenocel.predictors.cellgemma import (
    MODEL_ID,
    MODEL_REVISION,
    SZALAI_DECOUPLED_REF_V01,
    SZALAI_PROLIF_DOWN,
    SZALAI_STRESS_UP,
    V2_GATE_B3_VERDICT,
    InferenceCache,
    NumPyExpressionDecoder,
    SamplingParams,
    SimulationContextAssets,
    Stage1Generation,
    compute_decoupled_szalai_viability,
)
from phenocel.schemas import (
    BackendType,
    ContextId,
    DecoderName,
    PerturbationSpecV2,
    QuantizationType,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DECODERS = REPO_ROOT / "tests" / "fixtures" / "decoders"

SYNTH_GENES: tuple[str, ...] = (
    "DDIT3",
    "ATF3",
    "ATF4",
    "CDKN1A",
    "GADD45A",
    "HSPA1A",
    "MKI67",
    "TOP2A",
    "CDK1",
    "BIRC5",
    "EGFR",
    "MYC",
    "ABL1",
    "MTOR",
)


class _FakeBatchBackend:
    def __init__(
        self,
        outputs: Sequence[str],
        *,
        backend_type: BackendType = "local_transformers",
        quantization: QuantizationType = "bf16",
    ) -> None:
        self._outputs = list(outputs)
        self._backend_type = backend_type
        self._quantization = quantization
        self.prompts_seen: list[str] = []
        self._cursor = 0

    @property
    def backend_type(self) -> BackendType:
        return self._backend_type

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def model_revision(self) -> str:
        return MODEL_REVISION

    @property
    def quantization(self) -> QuantizationType:
        return self._quantization

    @property
    def precision_warning(self) -> str | None:
        return None

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        gens = await self.generate_stage1_batch([prompt] * params.n_repeats, params)
        return [g.raw_text for g in gens]

    async def generate_stage1_batch(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        _ = params
        out: list[Stage1Generation] = []
        for prompt in prompts:
            self.prompts_seen.append(prompt)
            text = self._outputs[self._cursor % len(self._outputs)]
            self._cursor += 1
            out.append(
                Stage1Generation(
                    raw_text=text,
                    finish_reason="eos",
                    generated_tokens=len(text.split()),
                    latency_s=0.01,
                    backend_type=self._backend_type,
                    model_id=MODEL_ID,
                    model_revision=MODEL_REVISION,
                    quantization=self._quantization,
                )
            )
        return out

    async def aclose(self) -> None:
        return None


def _make_stage2_assets(
    context_id: ContextId,
    decoder_name: DecoderName,
) -> SimulationContextAssets:
    decoder = NumPyExpressionDecoder.from_dir(FIXTURES_DECODERS / decoder_name)
    rng = np.random.default_rng(42)
    ctrl = rng.uniform(0.1, 2.0, size=(5, len(SYNTH_GENES))).astype(np.float32)
    mean_delta = {g: 0.01 for g in SYNTH_GENES}
    kg_sentences = {
        "MTOR": "MTOR\nSerine/threonine protein kinase regulating cell growth and autophagy.",
        "ABL1": "ABL1\nNon-receptor tyrosine kinase involved in cell differentiation and division.",
    }
    return SimulationContextAssets(
        context_id=context_id,
        decoder_name=decoder_name,
        native_genes=SYNTH_GENES,
        output_genes=SYNTH_GENES,
        output_native_indices=None,
        control_cells=ctrl,
        mean_delta_global=mean_delta,
        decoder=decoder,
        kg_sentences=kg_sentences,
    )


def _make_rpe1_stage1_only_assets() -> Stage1OnlyContextAssets:
    rng = np.random.default_rng(7)
    ctrl = rng.uniform(0.1, 2.0, size=(5, len(SYNTH_GENES))).astype(np.float32)
    return Stage1OnlyContextAssets(
        context_key="rpe1",
        native_genes=SYNTH_GENES,
        output_genes=SYNTH_GENES,
        control_cells=ctrl,
        mean_delta_global={g: 0.01 for g in SYNTH_GENES},
    )


def test_resolve_cellgemma_route_allowlist_and_zero_silent_substitution() -> None:
    tahoe_spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="tahoe_100m_full",
        drug_name="Trametinib",
        smiles="CC",
        concentration_um=0.5,
    )
    route = resolve_cellgemma_route(tahoe_spec)
    assert route.context_key == "tahoe_solid"
    assert route.decoder_name == "tahoe"
    assert route.stage1_only is False

    # K562 small molecule -> tahoe decoder (12142 -> 1543 renorm); CRISPRi -> k562 decoder
    k562_drug = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="k562_aligned",
        drug_name="Imatinib",
        smiles="CC",
        concentration_um=0.5,
    )
    assert resolve_cellgemma_route(k562_drug).decoder_name == "tahoe"

    k562_crispr = PerturbationSpecV2(
        modality="crispr_knockdown",
        pack_id="replogle_k562",
        gene_symbol="ABL1",
    )
    assert resolve_cellgemma_route(k562_crispr).decoder_name == "k562"

    # Mismatched explicit decoder rejected
    with pytest.raises(ValueError, match="12142->1543"):
        resolve_cellgemma_route(
            PerturbationSpecV2(
                modality="crispr_knockdown",
                pack_id="k562_aligned",
                decoder_name="tahoe",
                gene_symbol="ABL1",
            )
        )

    # RPE1 drug forbids decoders/tahoe, permits stage1_only
    with pytest.raises(ValueError, match="forbidden"):
        resolve_cellgemma_route(
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="replogle_rpe1",
                decoder_name="tahoe",
                drug_name="Trametinib",
                smiles="CC",
                concentration_um=0.5,
            )
        )
    rpe1_route = resolve_cellgemma_route(
        PerturbationSpecV2(
            modality="small_molecule",
            pack_id="replogle_rpe1",
            drug_name="Trametinib",
            smiles="CC",
            concentration_um=0.5,
        )
    )
    assert rpe1_route.context_key == "rpe1"
    assert rpe1_route.decoder_name is None
    assert rpe1_route.stage1_only is True

    # Specific cell_line on pooled tahoe_solid rejected (Tara: no silent pooled substitution)
    for bad_line in ("PBMC", "A549", "K562", "RPE1"):
        with pytest.raises(ValueError, match="pooled 'tahoe_solid'"):
            resolve_cellgemma_route(
                PerturbationSpecV2(
                    modality="small_molecule",
                    pack_id="tahoe_100m_full",
                    cell_line=bad_line,
                    drug_name="Trametinib",
                    smiles="CC",
                    concentration_um=0.5,
                )
            )

    # Unknown pack_id rejected (no silent substitution to tahoe_solid)
    with pytest.raises(ValueError, match="silent substitution"):
        resolve_cellgemma_route(
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="emeraldbay",
                drug_name="Trametinib",
                smiles="CC",
                concentration_um=0.5,
            )
        )


def test_decoupled_szalai_exact_anchors_and_rpe1_tara() -> None:
    w = np.zeros(len(SYNTH_GENES), dtype=np.float64)
    w[0] = 1.0  # DDIT3 (stress up)
    w[1] = 0.63  # ATF3 (stress up)
    w[6] = -1.0  # MKI67 (prolif down)

    v_tahoe = compute_decoupled_szalai_viability(
        w, SYNTH_GENES, "tahoe_solid", indication_context="oncology"
    )
    assert v_tahoe.viability_status == "not_measured"
    assert v_tahoe.experimental_source is None
    assert v_tahoe.viability_score is None
    assert v_tahoe.selectivity_index is None
    assert v_tahoe.szalai_acute_stress_z is not None
    assert v_tahoe.szalai_prolif_arrest_z is not None
    assert "oncology" in v_tahoe.advisory_note.lower()

    # Verify exact mathematical parity with SZALAI_DECOUPLED_REF_V01
    norm_w = float(np.linalg.norm(w))
    cos_acute = (1.0 + 0.63) / (norm_w * math.sqrt(len(SZALAI_STRESS_UP)) + 1e-12)
    expected_acute_z = (
        cos_acute - SZALAI_DECOUPLED_REF_V01["tahoe_solid"]["acute_stress_z"][0]
    ) / SZALAI_DECOUPLED_REF_V01["tahoe_solid"]["acute_stress_z"][1]
    assert v_tahoe.szalai_acute_stress_z == pytest.approx(expected_acute_z, rel=1e-9, abs=1e-9)

    cos_prolif = 1.0 / (norm_w * math.sqrt(len(SZALAI_PROLIF_DOWN)) + 1e-12)
    expected_prolif_z = (
        cos_prolif - SZALAI_DECOUPLED_REF_V01["tahoe_solid"]["prolif_arrest_z"][0]
    ) / SZALAI_DECOUPLED_REF_V01["tahoe_solid"]["prolif_arrest_z"][1]
    assert v_tahoe.szalai_prolif_arrest_z == pytest.approx(expected_prolif_z, rel=1e-9, abs=1e-9)

    # RPE1 has no verified Szalai anchor -> strict Tara not_measured (never reuse tahoe_solid)
    v_rpe1 = compute_decoupled_szalai_viability(w, SYNTH_GENES, "rpe1")
    assert v_rpe1.viability_status == "not_measured"
    assert v_rpe1.szalai_acute_stress_z is None
    assert v_rpe1.szalai_prolif_arrest_z is None
    assert v_rpe1.severity == "not_measured"


@pytest.mark.asyncio
async def test_cellgemma_predictor_v2_gate_b3_and_confidence_ceiling(tmp_path: Path) -> None:
    backend = _FakeBatchBackend(["+EGFR +DDIT3 -MYC -MKI67"])
    cache = InferenceCache(tmp_path / "cache.sqlite")
    assets = _make_stage2_assets("tahoe_solid", "tahoe")

    predictor = CellGemmaPredictor(
        backend=backend,
        cache=cache,
        assets_provider=lambda _r, _s: assets,
    )
    assert isinstance(predictor, PerturbationPredictor)
    assert predictor.predictor_id == CELLGEMMA_PREDICTOR_ID
    assert predictor.evidence_tier == "virtual_cell_gpu"
    assert predictor.license_tier == "commercial_safe"
    assert predictor.upstream_license == "Apache-2.0"

    # 1) in_distribution with n_repeats=3 -> ceiling is strictly "moderate" (never "high")
    in_dist_spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="tahoe_100m_full",
        drug_name="Trametinib",
        smiles="CC",
        concentration_um=0.5,
    )
    art_id = await predictor.predict(
        PredictionRequest(spec=in_dist_spec, domain_status="in_distribution", n_repeats=3)
    )
    assert art_id.stage2_status == "measured"
    assert art_id.predicted_lfc is not None
    assert art_id.n_genes_measured == len(SYNTH_GENES)
    assert art_id.confidence.status == "moderate"
    assert art_id.cache_misses == 3 and art_id.cache_hits == 0
    assert art_id.provenance.evidence_tier == "virtual_cell_gpu"
    assert art_id.provenance.predictor_id == CELLGEMMA_PREDICTOR_ID
    assert art_id.provenance.air_gapped is True
    summary_id = art_id.to_summary_response("sim_in_dist")
    assert len(summary_id.model_dump_json().encode("utf-8")) <= 4096

    # Second call hits SQLite cache
    art_id_cached = await predictor.predict(
        PredictionRequest(spec=in_dist_spec, domain_status="in_distribution", n_repeats=3)
    )
    assert art_id_cached.cache_hits == 3 and art_id_cached.cache_misses == 0

    # 2) n_repeats < 3 -> confidence downgraded to "low"
    art_few = await predictor.predict(
        PredictionRequest(spec=in_dist_spec, domain_status="in_distribution", n_repeats=2)
    )
    assert art_few.confidence.status == "low"
    assert "few_simulation_repeats" in art_few.confidence.reasons

    # 3) V2-Gate-B3 anonymous COMPOUND_001 SMILES under zero_shot_OOD + high dose >= 5 uM
    anon_spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="tahoe_100m_full",
        drug_name="COMPOUND_001",
        smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
        concentration_um=5.0,
    )
    art_anon = await predictor.predict(
        PredictionRequest(
            spec=anon_spec,
            domain_status="zero_shot_OOD",
            indication_context="non_oncology",
            n_repeats=3,
        )
    )
    assert art_anon.confidence.status == "low"
    assert "zero_shot_ood_virtual_cell" in art_anon.confidence.reasons
    assert art_anon.metadata["v2_gate_b3_verdict"] == V2_GATE_B3_VERDICT
    assert art_anon.metadata["anonymous_smiles_conditioning"] is True
    assert art_anon.metadata["wet_lab_equivalent"] is False
    assert art_anon.metadata["acute_stress_plateau_risk"] is True
    assert any("5.0 uM" in w for w in art_anon.warnings)
    assert any("PASS_STRUCTURAL_GENUINE" in w for w in art_anon.warnings)
    # Prompt contract preserved verbatim
    assert any(
        p.startswith("<bos><|turn>user\nExamine how the single-cell sample")
        for p in backend.prompts_seen
    )
    assert any("Drug name: COMPOUND_001" in p for p in backend.prompts_seen)
    summary_anon = art_anon.to_summary_response("sim_anon")
    assert len(summary_anon.model_dump_json().encode("utf-8")) <= 4096

    # 4) Named drug under zero_shot_OOD -> anonymous_smiles_conditioning=False (WARN #1)
    art_named_ood = await predictor.predict(
        PredictionRequest(spec=in_dist_spec, domain_status="zero_shot_OOD", n_repeats=3)
    )
    assert art_named_ood.metadata["anonymous_smiles_conditioning"] is False
    assert art_named_ood.confidence.status == "low"

    # 5) Anonymous COMPOUND_001 passed with in_distribution -> forced to zero_shot_OOD & low
    art_anon_forced = await predictor.predict(
        PredictionRequest(spec=anon_spec, domain_status="in_distribution", n_repeats=3)
    )
    assert art_anon_forced.domain_status == "zero_shot_OOD"
    assert art_anon_forced.provenance.domain_status == "zero_shot_OOD"
    assert art_anon_forced.confidence.status == "low"
    assert art_anon_forced.metadata["anonymous_smiles_conditioning"] is True

    await predictor.aclose()


@pytest.mark.asyncio
async def test_cellgemma_predictor_rpe1_stage1_only_tara_and_4kb_budget() -> None:
    backend = _FakeBatchBackend(["+EGFR +ABL1 -MYC -CDK1"])
    rpe1_assets = _make_rpe1_stage1_only_assets()

    def _provider(route: CellGemmaRoute, _spec: PerturbationSpecV2) -> Stage1OnlyContextAssets:
        assert route.context_key == "rpe1"
        assert route.stage1_only is True
        return rpe1_assets

    predictor = CellGemmaPredictor(backend=backend, assets_provider=_provider)
    rpe1_spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="replogle_rpe1",
        cell_line="RPE1",
        drug_name="COMPOUND_001",
        smiles="CCO",
        concentration_um=5.0,
    )
    art = await predictor.predict(
        PredictionRequest(spec=rpe1_spec, domain_status="zero_shot_OOD", n_repeats=3)
    )
    assert art.stage2_status == "not_measured"
    assert art.predicted_lfc is None
    assert art.predicted_expr is None
    assert not bool(np.any(art.measured_mask))
    assert art.n_genes_measured == 0
    assert art.metadata["stage2_status"] == "not_measured"
    assert art.metadata["n_stage1_genes"] == 4
    assert art.viability.viability_status == "not_measured"
    assert art.viability.szalai_acute_stress_z is None
    assert art.viability.szalai_prolif_arrest_z is None
    assert art.viability.severity == "not_measured"
    assert art.confidence.status == "low"
    assert "stage1_only_no_stage2_decoder" in art.confidence.reasons

    handle = art.to_artifact_handle("art_rpe1_s1", top_k=25)
    assert handle.kind == "simulation"
    assert handle.n_genes_measured == 0
    assert handle.top_up == ["EGFR", "ABL1"]
    assert handle.top_down == ["MYC", "CDK1"]

    summary = art.to_summary_response("art_rpe1_s1", top_k=25)
    encoded = summary.model_dump_json().encode("utf-8")
    assert len(encoded) <= 4096

    # Misconfigured assets_provider returning Stage 2 tahoe assets on RPE1 stage1_only rejected
    tahoe_assets = _make_stage2_assets("tahoe_solid", "tahoe")
    bad_provider_pred = CellGemmaPredictor(
        backend=backend, assets_provider=lambda _r, _s: tahoe_assets
    )
    with pytest.raises(ValueError, match="Stage1OnlyContextAssets"):
        await bad_provider_pred.predict(PredictionRequest(spec=rpe1_spec, n_repeats=1))

    # Mismatched context_key on Stage1OnlyContextAssets rejected
    wrong_key_assets = Stage1OnlyContextAssets(
        context_key="wrong_ctx",
        native_genes=SYNTH_GENES,
        output_genes=SYNTH_GENES,
        control_cells=rpe1_assets.control_cells,
        mean_delta_global=rpe1_assets.mean_delta_global,
    )
    wrong_key_pred = CellGemmaPredictor(
        backend=backend, assets_provider=lambda _r, _s: wrong_key_assets
    )
    with pytest.raises(ValueError, match="does not match routed context"):
        await wrong_key_pred.predict(PredictionRequest(spec=rpe1_spec, n_repeats=1))

    # Without assets_provider, RPE1 raises PredictorUnavailableError (never substitutes tahoe_solid)
    no_provider_predictor = CellGemmaPredictor(backend=backend)
    with pytest.raises(PredictorUnavailableError, match="never silently substituted"):
        await no_provider_predictor.predict(PredictionRequest(spec=rpe1_spec, n_repeats=1))


@pytest.mark.asyncio
async def test_cellgemma_predictor_gates_b_combinatorial_and_empty_abstain() -> None:
    # 1) Dual-drug combinatorial -> wet_lab_combinatorial_ground_truth_benchmarked=False
    backend = _FakeBatchBackend(["+EGFR -MYC"])
    tahoe_assets = _make_stage2_assets("tahoe_solid", "tahoe")
    predictor = CellGemmaPredictor(backend=backend, assets_provider=lambda _r, _s: tahoe_assets)

    dual_drug = PerturbationSpecV2(
        modality="combinatorial",
        pack_id="tahoe_100m_full",
        components=[
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="tahoe_100m_full",
                drug_name="DrugA",
                smiles="CC",
                concentration_um=0.5,
            ),
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="tahoe_100m_full",
                drug_name="DrugB",
                smiles="CCC",
                concentration_um=0.5,
            ),
        ],
    )
    art_dd = await predictor.predict(
        PredictionRequest(spec=dual_drug, domain_status="in_distribution", n_repeats=3)
    )
    assert art_dd.metadata["wet_lab_combinatorial_ground_truth_benchmarked"] is False
    assert art_dd.metadata["combinatorial_regime"] == "reproducible_nonadditive_model_residual"
    assert art_dd.confidence.status == "low"
    assert any("wet-lab combinatorial" in w.lower() for w in art_dd.warnings)

    # 2) Dual-CRISPRi combinatorial -> linear_composition_only
    k562_assets = _make_stage2_assets("k562_aligned", "k562")
    predictor_k562 = CellGemmaPredictor(backend=backend, assets_provider=lambda _r, _s: k562_assets)
    dual_crispr = PerturbationSpecV2(
        modality="combinatorial",
        pack_id="replogle_k562",
        components=[
            PerturbationSpecV2(
                modality="crispr_knockdown",
                pack_id="replogle_k562",
                gene_symbol="MTOR",
            ),
            PerturbationSpecV2(
                modality="crispr_knockdown",
                pack_id="replogle_k562",
                gene_symbol="ABL1",
            ),
        ],
    )
    art_dc = await predictor_k562.predict(
        PredictionRequest(spec=dual_crispr, domain_status="in_distribution", n_repeats=3)
    )
    assert art_dc.metadata["combinatorial_regime"] == "linear_composition_only"
    assert art_dc.confidence.status == "low"
    assert any("linear_composition_only" in w for w in art_dc.warnings)

    # 3) Empty Stage 1 generation across all repeats -> confidence.status == "abstain"
    empty_backend = _FakeBatchBackend(["   ", "NOT_A_GENE"])
    empty_predictor = CellGemmaPredictor(
        backend=empty_backend,
        assets_provider=lambda _r, _s: tahoe_assets,
    )
    art_empty = await empty_predictor.predict(
        PredictionRequest(
            spec=PerturbationSpecV2(
                modality="small_molecule",
                pack_id="tahoe_100m_full",
                drug_name="Trametinib",
                smiles="CC",
                concentration_um=0.5,
            ),
            domain_status="in_distribution",
            n_repeats=2,
        )
    )
    assert art_empty.confidence.status == "abstain"
    assert "empty_stage1_generation" in art_empty.confidence.reasons


@pytest.mark.asyncio
async def test_worst_case_summary_response_within_4kb_mcp_budget() -> None:
    """Worst-case 50-gene (25 up + 25 down) dual-drug + nf4 + >=5 uM + OOD summary <= 4096 B."""
    up_genes = tuple(f"GENEUP{i:02d}" for i in range(25))
    down_genes = tuple(f"GENEDN{i:02d}" for i in range(25))
    all_genes = SYNTH_GENES + up_genes + down_genes
    stage1_text = " ".join(f"+{g}" for g in up_genes) + " " + " ".join(f"-{g}" for g in down_genes)

    decoder = NumPyExpressionDecoder.from_dir(FIXTURES_DECODERS / "tahoe")
    rng = np.random.default_rng(123)
    ctrl = rng.uniform(0.1, 2.0, size=(3, len(all_genes))).astype(np.float32)
    assets = SimulationContextAssets(
        context_id="tahoe_solid",
        decoder_name="tahoe",
        native_genes=all_genes,
        output_genes=all_genes,
        output_native_indices=None,
        control_cells=ctrl,
        mean_delta_global={g: 0.01 for g in all_genes},
        decoder=decoder,
    )
    backend = _FakeBatchBackend([stage1_text], quantization="nf4")
    predictor = CellGemmaPredictor(backend=backend, assets_provider=lambda _r, _s: assets)

    dual_spec = PerturbationSpecV2(
        modality="combinatorial",
        pack_id="tahoe_100m_full",
        components=[
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="tahoe_100m_full",
                drug_name="COMPOUND_001",
                smiles="CC(=O)OC1=CC=CC=C1C(=O)O",
                concentration_um=5.0,
            ),
            PerturbationSpecV2(
                modality="small_molecule",
                pack_id="tahoe_100m_full",
                drug_name="COMPOUND_002",
                smiles="CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
                concentration_um=5.0,
            ),
        ],
    )
    art = await predictor.predict(
        PredictionRequest(
            spec=dual_spec,
            domain_status="zero_shot_OOD",
            indication_context="non_oncology",
            n_repeats=3,
        )
    )
    summary = art.to_summary_response("art_worst_case_50_genes", top_k=25)
    assert len(summary.artifact_handle.top_up) == 25
    assert len(summary.artifact_handle.top_down) == 25
    raw_bytes = summary.model_dump_json().encode("utf-8")
    assert len(raw_bytes) <= 4096, f"Summary exceeded 4 KB budget: {len(raw_bytes)} bytes"


def test_legacy_inference_shim_identity_parity() -> None:
    """``phenocel.inference`` re-exports canonical symbols without duplication."""
    assert legacy_inference.ForwardSimulator is cellgemma_pkg.ForwardSimulator
    assert legacy_inference.NumPyExpressionDecoder is cellgemma_pkg.NumPyExpressionDecoder
    assert legacy_inference.PromptBuilder is cellgemma_pkg.PromptBuilder
    assert legacy_inference.InferenceCache is cellgemma_pkg.InferenceCache
    assert legacy_inference.LocalTransformersBackend is cellgemma_pkg.LocalTransformersBackend
    assert legacy_inference.RemoteHTTPBackend is cellgemma_pkg.RemoteHTTPBackend
    assert legacy_inference.NullBackend is cellgemma_pkg.NullBackend
    assert legacy_inference.BNB_SKIP_MODULES is cellgemma_pkg.BNB_SKIP_MODULES
    assert issubclass(legacy_inference.BackendUnavailableError, PredictorUnavailableError)
