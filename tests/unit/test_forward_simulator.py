"""Unit tests for ForwardSimulator, Stage 1 dedup, Szalai guardrail, and asset loading."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from phenocel.inference.backends import (
    MODEL_ID,
    MODEL_REVISION,
    SamplingParams,
    Stage1Generation,
)
from phenocel.inference.cache import InferenceCache
from phenocel.inference.decoder_numpy import NumPyExpressionDecoder
from phenocel.inference.prompt_builder import compute_mean_shift_baseline
from phenocel.inference.simulator import (
    SZALAI_PROLIF_DOWN,
    SZALAI_REF_V01,
    SZALAI_STRESS_UP,
    TAHOE_TARGET_UMI,
    ForwardSimulator,
    SimulationContextAssets,
    aggregate_repeat_prompt_sha256,
    compute_szalai_toxicity,
    load_simulation_assets,
    parse_and_dedup_stage1,
)
from phenocel.schemas import BackendType, PerturbationSpec, QuantizationType
from phenocel.scoring.dual_space import robust_zscore
from phenocel.scoring.guardrails import build_toxicity_alert

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DECODERS = REPO_ROOT / "tests" / "fixtures" / "decoders"


class _FakeBatchBackend:
    """Deterministic in-memory backend implementing ``generate_stage1_batch``."""

    def __init__(
        self,
        outputs_by_call: Sequence[str],
        *,
        backend_type: BackendType = "remote_http",
        quantization: QuantizationType = "bf16",
        precision_warning: str | None = None,
    ) -> None:
        self._outputs = list(outputs_by_call)
        self._backend_type = backend_type
        self._quantization = quantization
        self._precision_warning = precision_warning
        self.calls: list[list[str]] = []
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
        return self._precision_warning

    async def generate_stage1_batch(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        _ = params
        self.calls.append(list(prompts))
        results: list[Stage1Generation] = []
        for _ in prompts:
            text = self._outputs[self._cursor % len(self._outputs)]
            self._cursor += 1
            results.append(
                Stage1Generation(
                    raw_text=text,
                    finish_reason="eos_or_eot",
                    generated_tokens=len(text.split()),
                    latency_s=0.05,
                    backend_type=self._backend_type,
                    model_id=MODEL_ID,
                    model_revision=MODEL_REVISION,
                    quantization=self._quantization,
                    precision_warning=self._precision_warning,
                )
            )
        return results

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        gens = await self.generate_stage1_batch([prompt] * params.n_repeats, params)
        return [g.raw_text for g in gens]

    async def aclose(self) -> None:
        return None


def _make_tahoe_assets(
    *,
    genes: tuple[str, ...] | None = None,
    n_cells: int = 3,
    szalai_ref_median: float | None = None,
    szalai_ref_scale: float | None = None,
) -> SimulationContextAssets:
    base_genes = genes or (
        "EGFR",
        "MYC",
        "TP53",
        "GAPDH",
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
    )
    rng = np.random.default_rng(42)
    ctrl = rng.uniform(0.1, 2.5, size=(n_cells, len(base_genes))).astype(np.float32)
    mean_delta = {g: 0.05 if idx % 2 == 0 else -0.02 for idx, g in enumerate(base_genes)}
    decoder = NumPyExpressionDecoder.from_dir(FIXTURES_DECODERS / "tahoe")
    return SimulationContextAssets(
        context_id="tahoe_solid",
        decoder_name="tahoe",
        native_genes=base_genes,
        output_genes=base_genes,
        output_native_indices=None,
        control_cells=ctrl,
        mean_delta_global=mean_delta,
        decoder=decoder,
        szalai_ref_median=szalai_ref_median,
        szalai_ref_scale=szalai_ref_scale,
    )


def test_parse_and_dedup_stage1_first_occurrence_wins_across_signs() -> None:
    vocab = {"MYC", "EGFR", "TP53", "GAPDH"}
    raw = "+MYC -EGFR +MYC -MYC +OOV +rats -Fug BARE + - +TP53 -TP53 -GAPDH"
    up, down, stats = parse_and_dedup_stage1(raw, vocab)

    assert up == ["MYC", "TP53"]
    assert down == ["EGFR", "GAPDH"]
    assert set(up) & set(down) == set()
    assert stats["n_unique_up"] == 2
    assert stats["n_unique_down"] == 2
    assert stats["n_duplicate"] == 3
    assert stats["n_sign_conflict"] == 2  # -MYC and -TP53 contradicted earlier +

    # Direct 1:1 parity against scripts/build_index_modal.py:parse_and_dedup_stage1.
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_index_modal as bim

    up_ref, down_ref, stats_ref = bim.parse_and_dedup_stage1(raw, frozenset(vocab))
    assert (up, down, stats) == (up_ref, down_ref, stats_ref)


def test_szalai_toxicity_exact_parity_with_null_builder_and_guardrails() -> None:
    genes = (*SZALAI_STRESS_UP, *SZALAI_PROLIF_DOWN, "EGFR", "MYC")
    # Construct strongly stressed Stage 1 consensus vector (positive on UP, negative on DOWN).
    w_high = np.array(
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, -0.9, -0.8, -0.7, -0.6, 0.1, -0.1], dtype=np.float64
    )
    w_neutral = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.5], dtype=np.float64
    )

    alert_high = compute_szalai_toxicity(w_high, genes, "tahoe_solid")
    assert alert_high.severity == "high"
    assert alert_high.is_pan_toxic_confounder is True
    assert alert_high.stress_genes_triggered == [
        *(f"+{g}" for g in SZALAI_STRESS_UP),
        *(f"-{g}" for g in SZALAI_PROLIF_DOWN),
    ]

    # Verify exact numerical formula against build_null_distributions.py & guardrails.py.
    v_stress = np.array([1, 1, 1, 1, 1, 1, -1, -1, -1, -1, 0, 0], dtype=np.float64)
    expected_cos = float(
        np.dot(w_high, v_stress) / (np.linalg.norm(w_high) * math.sqrt(10.0) + 1e-12)
    )
    med, scale = SZALAI_REF_V01["tahoe_solid"]
    expected_z = (expected_cos - med) / scale
    assert math.isclose(alert_high.viability_stress_score, expected_z, rel_tol=1e-12, abs_tol=1e-12)

    expected_guardrail = build_toxicity_alert(expected_z, alert_high.stress_genes_triggered)
    assert alert_high == expected_guardrail

    # Neutral profile -> severity "none"
    alert_none = compute_szalai_toxicity(w_neutral, genes, "tahoe_solid")
    assert alert_none.severity == "none"
    assert alert_none.is_pan_toxic_confounder is False
    assert alert_none.stress_genes_triggered == []

    # Moderate zone (2.0 < z <= 3.0) via explicit calibration parameters.
    w_mod = np.zeros(len(genes), dtype=np.float64)
    w_mod[0] = 1.0  # +DDIT3 only -> raw_cos = 1 / sqrt(10) = 0.316227766...
    raw_cos_mod = 1.0 / math.sqrt(10.0)
    # Pick med & scale so z == 2.5 exactly.
    alert_mod = compute_szalai_toxicity(
        w_mod, genes, "k562_aligned", ref_median=raw_cos_mod - 0.25, ref_scale=0.1
    )
    assert math.isclose(alert_mod.viability_stress_score, 2.5, abs_tol=1e-9)
    assert alert_mod.severity == "moderate"
    assert alert_mod.is_pan_toxic_confounder is True
    assert alert_mod.stress_genes_triggered == ["+DDIT3"]
    assert alert_mod == build_toxicity_alert(alert_mod.viability_stress_score, ["+DDIT3"])

    # Also cross-check raw cosine against scripts/build_null_distributions.py directly.
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_null_distributions as bnd

    csr = sparse.csr_matrix(np.vstack([w_high, w_neutral]).astype(np.float32))
    bnd_out = bnd.compute_szalai_guardrail(csr, genes, ["small_molecule", "small_molecule"])
    assert math.isclose(
        float(bnd_out["viability_stress_raw_cosine"][0]), expected_cos, abs_tol=1e-6
    )
    assert bnd_out["stress_genes_triggered"][0] == alert_high.stress_genes_triggered
    alert_matched = compute_szalai_toxicity(
        w_high,
        genes,
        "tahoe_solid",
        ref_median=bnd_out["szalai_ref_median"],
        ref_scale=bnd_out["szalai_ref_scale"],
    )
    assert math.isclose(
        alert_matched.viability_stress_score,
        float(bnd_out["viability_stress_score"][0]),
        abs_tol=1e-5,
    )


@pytest.mark.asyncio
async def test_forward_simulator_caching_provenance_and_defensive_clamp(tmp_path: Path) -> None:
    assets = _make_tahoe_assets(n_cells=3)
    cache = InferenceCache(tmp_path / "sim_cache.sqlite")
    backend = _FakeBatchBackend(["+MYC -EGFR +DDIT3", "+MYC -MKI67", "+TP53 -EGFR"])
    sim = ForwardSimulator(backend, cache=cache)

    spec = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="Imatinib",
        smiles="Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        concentration_um=0.5,
    )
    params = SamplingParams(n_repeats=3, max_new_tokens=512)

    # First run: all 3 repeats miss cache and are batched into 1 backend call.
    res1 = await sim.simulate(spec, assets, params=params)
    assert res1.cache_hits == 0
    assert res1.cache_misses == 3
    assert len(backend.calls) == 1
    assert len(backend.calls[0]) == 3
    assert res1.prediction.provenance.cache_hit is False
    assert res1.prediction.n_repeats == 3
    assert res1.output_genes == assets.output_genes
    assert res1.prediction.genes == list(assets.output_genes)
    assert res1.stage1_weights.shape == (len(assets.output_genes),)
    assert all(x >= 0.0 for x in res1.prediction.predicted_expr)
    assert set(res1.prediction.stage1_up) & set(res1.prediction.stage1_down) == set()

    # Multi-repeat prompt_sha256 contract (Adjustment #5).
    expected_multi_sha = hashlib.sha256(
        "\n".join(res1.repeat_prompt_hashes).encode("utf-8")
    ).hexdigest()
    assert res1.prediction.provenance.prompt_sha256 == expected_multi_sha
    assert aggregate_repeat_prompt_sha256([res1.repeat_prompt_hashes[0]]) == (
        res1.repeat_prompt_hashes[0]
    )

    # Second run: 100% cache hit -> ZERO backend calls and bit-exact identical vectors.
    res2 = await sim.simulate(spec, assets, params=params)
    assert res2.cache_hits == 3
    assert res2.cache_misses == 0
    assert len(backend.calls) == 1  # unchanged!
    assert res2.prediction.provenance.cache_hit is True
    np.testing.assert_array_equal(res1.stage1_weights, res2.stage1_weights)
    assert res1.prediction.predicted_lfc == res2.prediction.predicted_lfc
    assert res1.prediction.predicted_expr == res2.prediction.predicted_expr

    # Single-repeat run uses prompt_sha256[0] directly (and hits cached repeat 0!).
    res_single = await sim.simulate(
        spec, assets, params=SamplingParams(n_repeats=1, max_new_tokens=512)
    )
    assert res_single.cache_hits == 1
    assert res_single.cache_misses == 0
    assert res_single.prediction.provenance.prompt_sha256 == res_single.repeat_prompt_hashes[0]

    # use_cache=False bypasses SQLite cache and invokes backend again.
    res_nocache = await sim.simulate(
        spec, assets, params=SamplingParams(n_repeats=1, max_new_tokens=512), use_cache=False
    )
    assert res_nocache.cache_hits == 0
    assert res_nocache.cache_misses == 1
    assert len(backend.calls) == 2

    # Partial cache hit: expand from 3 cached repeats to 4 -> backend receives only 1 prompt.
    res_partial = await sim.simulate(
        spec, assets, params=SamplingParams(n_repeats=4, max_new_tokens=512)
    )
    assert res_partial.cache_hits == 3
    assert res_partial.cache_misses == 1
    assert res_partial.prediction.provenance.cache_hit is False
    assert len(backend.calls[-1]) == 1


@pytest.mark.asyncio
async def test_forward_simulator_defensive_clamp_eliminates_negative_1ulp() -> None:
    """Verify negative -1.455e-11 float32 Stage 2 artifacts are clamped to 0.0 cleanly."""

    class _NegativeTinyDecoder:
        def reconstruct(
            self,
            stage1_output: Any,
            genes: Sequence[str],
            ctrl_expr: Any,
            baseline: Any,
        ) -> tuple[np.ndarray, np.ndarray]:
            _ = (stage1_output, genes, baseline)
            pred = np.array([-1.455e-11, 0.5], dtype=np.float32)
            lfc = pred - np.asarray(ctrl_expr, dtype=np.float32)
            return pred, lfc

    ctrl = np.array([[0.25, 0.5]], dtype=np.float32)
    assets = SimulationContextAssets(
        context_id="tahoe_solid",
        decoder_name="tahoe",
        native_genes=("EGFR", "MYC"),
        output_genes=("EGFR", "MYC"),
        output_native_indices=None,
        control_cells=ctrl,
        mean_delta_global={"EGFR": 0.0, "MYC": 0.0},
        decoder=_NegativeTinyDecoder(),  # type: ignore[arg-type]
    )
    backend = _FakeBatchBackend(["-EGFR +MYC"])
    sim = ForwardSimulator(backend)
    spec = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="TestDrug",
        smiles="CCO",
        concentration_um=0.5,
    )
    res = await sim.simulate(spec, assets, params=SamplingParams(n_repeats=1))
    assert res.prediction.predicted_expr[0] == 0.0
    assert math.isclose(res.prediction.predicted_lfc[0], -0.25, abs_tol=1e-6)


@pytest.mark.asyncio
async def test_forward_simulator_k562_native_projection_and_index_parity() -> None:
    """Verify native-first Stage 2 reconstruction + 1:1 parity with build_index_modal."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_index_modal as bim

    native_genes = ("HBG2", "MYC", "HDAC1", "K562_ONLY", "DDIT3", "MKI67")
    shared_genes = ("HBG2", "MYC", "HDAC1", "DDIT3", "MKI67")
    proj_idx = np.array([0, 1, 2, 4, 5], dtype=np.int64)

    rng = np.random.default_rng(123)
    ctrl_cells = rng.uniform(0.2, 3.0, size=(3, len(native_genes))).astype(np.float32)
    mean_delta = {g: 0.03 * (i - 2) for i, g in enumerate(native_genes)}
    decoder = NumPyExpressionDecoder.from_dir(FIXTURES_DECODERS / "k562")
    kg = {"HDAC1": "HDAC1 encodes histone deacetylase 1 involved in chromatin remodeling."}

    assets = SimulationContextAssets(
        context_id="k562_aligned",
        decoder_name="k562",
        native_genes=native_genes,
        output_genes=shared_genes,
        output_native_indices=proj_idx,
        control_cells=ctrl_cells,
        mean_delta_global=mean_delta,
        decoder=decoder,
        kg_sentences=kg,
    )

    rep_texts = [
        "+K562_ONLY +HBG2 -MYC +DDIT3 -MKI67",
        "+HBG2 +K562_ONLY -HDAC1 -MYC +HBG2",
        "-MYC +DDIT3 -K562_ONLY +HBG2",
    ]
    backend = _FakeBatchBackend(rep_texts, backend_type="local_transformers", quantization="nf4")
    sim = ForwardSimulator(backend)
    spec = PerturbationSpec(
        modality="crispr_knockdown",
        context_id="k562_aligned",
        decoder_name="k562",
        gene_symbol="HDAC1",
    )

    res = await sim.simulate(spec, assets, params=SamplingParams(n_repeats=3))

    # CRISPRi + nf4 MUST emit CRISPRi-specific Gate 5 advisory in ProvenanceBlock.
    assert res.prediction.provenance.quantization == "nf4"
    assert res.prediction.provenance.precision_warning is not None
    assert "CRISPRi" in res.prediction.provenance.precision_warning
    assert "71.2%" in res.prediction.provenance.precision_warning

    # Exact 1:1 parity against build_index_modal.reconstruct_perturbation_vectors!
    ctrl_by_cell = {i: ctrl_cells[i] for i in range(3)}
    base_by_cell = {
        i: compute_mean_shift_baseline(ctrl_cells[i], native_genes, mean_delta) for i in range(3)
    }
    repeat_records = [
        {"cell_idx": i, "raw_text": txt, "error": None} for i, txt in enumerate(rep_texts)
    ]
    ref = bim.reconstruct_perturbation_vectors(
        repeat_records,
        native_genes=native_genes,
        context_genes=shared_genes,
        native_to_context_indices=proj_idx,
        decoder=decoder,
        ctrl_by_cell=ctrl_by_cell,
        baseline_by_cell=base_by_cell,
    )

    ref_w = np.zeros(len(shared_genes), dtype=np.float64)
    for col, val in zip(ref["stage1_cols"], ref["stage1_vals"], strict=True):
        ref_w[int(col)] = float(val)

    np.testing.assert_allclose(res.stage1_weights, ref_w, atol=1e-6, rtol=1e-6)

    # Adjustment #2 parity check: Stage 2 float16-promoted robust Z matches index row bit-for-bit!
    sim_lfc_f16 = np.asarray(res.prediction.predicted_lfc, dtype=np.float16)
    np.testing.assert_array_equal(sim_lfc_f16, ref["stage2_lfc_f16"])
    np.testing.assert_array_equal(
        robust_zscore(sim_lfc_f16.astype(np.float64)),
        robust_zscore(ref["stage2_lfc_f16"].astype(np.float64)),
    )


def test_load_simulation_assets_offline_and_k562_umi_renormalization(tmp_path: Path) -> None:
    assets_dir = tmp_path / "cellgemma_assets"
    tahoe_genes = ["EGFR", "MYC", "HDAC1", "HBG2", "TAHOE_ONLY"]
    k562_genes = ["HBG2", "MYC", "HDAC1", "EGFR", "K562_ONLY"]

    # Build realistic K562 control cells (~12142 UMI sum) and Tahoe cells (~1543 UMI sum).
    k562_umi = np.array([5000.0, 3500.0, 2500.0, 0.0, 1142.0], dtype=np.float64)
    tahoe_umi = np.array([600.0, 500.0, 300.0, 0.0, 143.0], dtype=np.float64)
    controls_payload = {
        "tahoe": {
            "genes": tahoe_genes,
            "cells": [
                {"cell_id": "t0", "expression": np.log1p(tahoe_umi).tolist()},
                {"cell_id": "t1", "expression": np.log1p(tahoe_umi).tolist()},
            ],
        },
        "k562": {
            "genes": k562_genes,
            "cells": [
                {"cell_id": "k0", "expression": np.log1p(k562_umi).tolist()},
                {"cell_id": "k1", "expression": np.log1p(k562_umi * 0.99).tolist()},
            ],
        },
    }
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "controls_sample.json").write_text(
        json.dumps(controls_payload), encoding="utf-8", newline="\n"
    )

    # Copy real 12.1 KB decoder weights & configs from fixtures + synthetic mean_delta_global.
    for dec_name, g_list in (("tahoe", tahoe_genes), ("k562", k562_genes)):
        dec_dir = assets_dir / "decoders" / dec_name
        dec_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "model.safetensors"):
            (dec_dir / fname).write_bytes((FIXTURES_DECODERS / dec_name / fname).read_bytes())
        (dec_dir / "mean_delta_global.json").write_text(
            json.dumps({g: 0.01 for g in g_list}), encoding="utf-8", newline="\n"
        )

    # 1. Small molecule in tahoe_solid works offline WITHOUT kg_sentences.json!
    tahoe_assets = load_simulation_assets(
        "tahoe_solid",
        "tahoe",
        modality="small_molecule",
        assets_dir=assets_dir,
        offline=True,
        n_control_cells=2,
    )
    assert tahoe_assets.native_genes == tuple(tahoe_genes)
    assert tahoe_assets.output_genes == tuple(tahoe_genes)
    assert tahoe_assets.output_native_indices is None
    assert tahoe_assets.kg_sentences is None
    assert tahoe_assets.baselines is not None

    # 2. Small molecule in k562_aligned renormalizes K562 -> 1543.0 UMIs on shared genes.
    k562_drug_assets = load_simulation_assets(
        "k562_aligned",
        "tahoe",
        modality="small_molecule",
        assets_dir=assets_dir,
        offline=True,
        n_control_cells=2,
    )
    assert k562_drug_assets.native_genes == tuple(tahoe_genes)
    assert k562_drug_assets.output_genes == ("HBG2", "MYC", "HDAC1", "EGFR")
    assert k562_drug_assets.output_native_indices is not None

    # Check exact 1543.0 UMI sum and 0.0 on Tahoe-only slot.
    renorm_cell0 = k562_drug_assets.control_cells[0]
    assert float(renorm_cell0[4]) == 0.0  # TAHOE_ONLY
    umi_sum_0 = float(np.expm1(renorm_cell0.astype(np.float64)).sum())
    assert math.isclose(umi_sum_0, TAHOE_TARGET_UMI, rel_tol=1e-4, abs_tol=0.1)

    # Ordinal invariance on positive shared genes: HBG2 > MYC > HDAC1.
    assert renorm_cell0[3] > renorm_cell0[1] > renorm_cell0[2] > 0.0

    # 3. CRISPRi offline requires kg_sentences.json -> FileNotFoundError when absent.
    with pytest.raises(FileNotFoundError, match="kg_sentences.json"):
        load_simulation_assets(
            "k562_aligned",
            "k562",
            modality="crispr_knockdown",
            assets_dir=assets_dir,
            offline=True,
            n_control_cells=2,
        )

    # Once kg_sentences.json exists, CRISPRi loads cleanly.
    (assets_dir / "kg_sentences.json").write_text(
        json.dumps({"HDAC1": "HDAC1 encodes histone deacetylase 1."}),
        encoding="utf-8",
        newline="\n",
    )
    k562_crispr_assets = load_simulation_assets(
        "k562_aligned",
        "k562",
        modality="crispr_knockdown",
        assets_dir=assets_dir,
        offline=True,
        n_control_cells=2,
    )
    assert k562_crispr_assets.native_genes == tuple(k562_genes)
    assert k562_crispr_assets.output_genes == ("HBG2", "MYC", "HDAC1", "EGFR")
    assert k562_crispr_assets.kg_sentences == {"HDAC1": "HDAC1 encodes histone deacetylase 1."}

    # 4. Unsupported (context_id, decoder_name) pairs fail fast to prevent UMI mismatches (WARN-1).
    for bad_ctx, bad_dec in (("k562_aligned", "sciplex"), ("tahoe_solid", "k562")):
        with pytest.raises(ValueError, match="UMI scale"):
            load_simulation_assets(
                bad_ctx,  # type: ignore[arg-type]
                bad_dec,  # type: ignore[arg-type]
                assets_dir=assets_dir,
                offline=True,
                n_control_cells=2,
            )
