"""Zero-GPU, Zero-Modal unit tests for pure-CPU helpers in ``scripts/smoke_test_modal.py``."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from phenocel.inference.decoder_numpy import NumPyExpressionDecoder
from phenocel.inference.prompt_builder import PREAMBLE, compute_prompt_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "smoke_test_modal.py"
FIXTURES_DECODERS_DIR = REPO_ROOT / "tests" / "fixtures" / "decoders"


def _load_smoke_module() -> ModuleType:
    """Import ``scripts/smoke_test_modal.py`` dynamically without mutating sys.path."""
    spec = importlib.util.spec_from_file_location("smoke_test_modal_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sm() -> ModuleType:
    return _load_smoke_module()


def _make_synthetic_controls_and_artifacts(
    *,
    n_cells: int = 10,
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, float]]]:
    """Create compact, deterministic synthetic controls/KG/mean_deltas with real marker genes."""
    core_genes = [
        "ABL1",
        "BCR",
        "HDAC1",
        "MTOR",
        "MYC",
        "EGFR",
        "HBG2",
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
    ]
    shared_extra = [f"GENE{i:03d}" for i in range(60)]
    shared_genes = core_genes + shared_extra

    k562_genes = shared_genes + ["K562ONLY1", "K562ONLY2"]
    # Permute tahoe & sciplex gene order intentionally to exercise column-order invariance.
    tahoe_genes = list(reversed(shared_genes)) + ["TAHOEONLY1", "TAHOEONLY2", "TAHOEONLY3"]
    sciplex_genes = shared_genes[::2] + shared_genes[1::2] + ["SCIPLEXONLY1"]

    rng = np.random.default_rng(12345)

    def _build_cells(genes: list[str], target_umi: float) -> list[dict[str, Any]]:
        cells: list[dict[str, Any]] = []
        for idx in range(n_cells):
            raw_counts = rng.integers(0, 25, size=len(genes)).astype(np.float64)
            # Ensure strictly positive values on key markers so Source: is rich.
            raw_counts[:10] += 5 + idx
            scaled = raw_counts * (target_umi / raw_counts.sum())
            expr = np.log1p(scaled).astype(np.float64).tolist()
            cells.append(
                {
                    "cell_id": f"cell_{idx}",
                    "prompt_sentence": "",
                    "expression": expr,
                }
            )
        return cells

    controls_all = {
        "tahoe": {
            "cell_line": "A549",
            "cell_line_id": "CVCL_0023",
            "genes": tahoe_genes,
            "cells": _build_cells(tahoe_genes, 1543.0),
        },
        "k562": {
            "cell_line": "K562",
            "cell_line_id": "CVCL_0004",
            "genes": k562_genes,
            "cells": _build_cells(k562_genes, 12142.0),
        },
    }
    kg_sentences = {
        gene: f"{gene}\n{gene} participates in cellular signaling and transcriptional regulation."
        for gene in set(k562_genes) | set(tahoe_genes) | set(sciplex_genes)
    }
    mean_deltas = {
        "tahoe": {g: float(0.01 * ((i % 5) - 2)) for i, g in enumerate(tahoe_genes)},
        "sciplex": {g: float(0.005 * ((i % 3) - 1)) for i, g in enumerate(sciplex_genes)},
        "k562": {g: float(0.02 * ((i % 4) - 1)) for i, g in enumerate(k562_genes)},
    }
    return controls_all, kg_sentences, mean_deltas


# ---------------------------------------------------------------------------
# 1. Zero-PyTorch, Zero-Modal, and Container-Safe Import Invariants
# ---------------------------------------------------------------------------


def test_zero_torch_zero_modal_and_container_safe_top_level_imports() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"), filename=str(SCRIPT_PATH))
    forbidden_top = {"torch", "transformers", "modal", "phenocel", "huggingface_hub"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_top, (
                    f"Forbidden top-level import {alias.name!r}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden_top, (
                f"Forbidden top-level import from {node.module!r}"
            )

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('s1b_mod', r'{SCRIPT_PATH}'); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['s1b_mod'] = mod; "
                "spec.loader.exec_module(mod); "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'modal' not in sys.modules; "
                "assert 'phenocel' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# 2. Pinned Constants & Verified Pilot Panel
# ---------------------------------------------------------------------------


def test_pinned_constants_and_verified_pilot_panel(sm: ModuleType) -> None:
    assert sm.MODEL_ID == "google/cellgemma-e4b"
    assert sm.MODEL_REVISION == "6212145e0131d3744171739ea5232afc6aaa7c76"
    assert sm.TAHOE_TARGET_UMI == 1543.0
    assert sm.K562_NATIVE_UMI == 12142.0
    assert sm.SCIPLEX_TARGET_UMI == 1000.0

    assert len(sm.PILOT_DRUGS) == 15
    positives = [d for d in sm.PILOT_DRUGS if d.role == "positive"]
    distractors = [d for d in sm.PILOT_DRUGS if d.role == "distractor"]
    assert [d.name for d in positives] == ["Imatinib", "Vorinostat", "Everolimus"]
    assert len(distractors) == 12
    assert len({d.name for d in sm.PILOT_DRUGS}) == 15
    assert len({d.inchikey for d in sm.PILOT_DRUGS}) == 15
    for drug in sm.PILOT_DRUGS:
        assert drug.smiles.strip() == drug.smiles and "\n" not in drug.smiles
        assert len(drug.inchikey) == 27 and drug.inchikey.count("-") == 2

    assert sm.GATE2_POSITIVE_PAIRS == {
        "ABL1": "Imatinib",
        "BCR": "Imatinib",
        "HDAC1": "Vorinostat",
        "MTOR": "Everolimus",
    }
    assert len(sm.SZALAI_STRESS_UP) == 6
    assert len(sm.SZALAI_PROLIF_DOWN) == 4


# ---------------------------------------------------------------------------
# 3. UMI Renormalization & Source: Ordinal Invariance
# ---------------------------------------------------------------------------


def test_renormalize_expression_to_umi_and_ordinal_invariance(sm: ModuleType) -> None:
    src_genes = ["G1", "G2", "G3", "G4", "G5", "SRC_ONLY"]
    dst_genes = ["DST_ONLY", "G4", "G2", "G5", "G1", "G3"]
    # Include an exact tie (G2 == G4) plus distinct values and a zero (G5).
    raw_umi = np.array([100.0, 40.0, 10.0, 40.0, 0.0, 500.0], dtype=np.float64)
    src_expr = np.log1p(raw_umi * (12142.0 / raw_umi.sum())).astype(np.float32)

    for target_umi in (sm.TAHOE_TARGET_UMI, sm.SCIPLEX_TARGET_UMI):
        renorm = sm.renormalize_expression_to_umi(src_expr, src_genes, dst_genes, target_umi)
        assert renorm.dtype == np.float32
        assert renorm.shape == (len(dst_genes),)
        assert renorm[0] == 0.0  # DST_ONLY must be zero
        assert renorm[3] == 0.0  # G5 was zero
        assert np.all(np.isfinite(renorm)) and np.all(renorm >= 0.0)
        umi_sum = float(np.expm1(renorm.astype(np.float64)).sum())
        np.testing.assert_allclose(umi_sum, target_umi, rtol=1e-5)
        assert sm.verify_source_ordinal_invariance(
            src_expr, src_genes, renorm, dst_genes, top_k=100
        )

        # Corrupting rank order must cause ordinal invariance check to return False.
        corrupted = renorm.copy()
        corrupted[4], corrupted[5] = corrupted[5], corrupted[4]  # swap G1 and G3
        assert not sm.verify_source_ordinal_invariance(
            src_expr, src_genes, corrupted, dst_genes, top_k=100
        )

        # Contaminating DST_ONLY with a positive value must fail invariance.
        contaminated = renorm.copy()
        contaminated[0] = np.float32(5.0)
        assert not sm.verify_source_ordinal_invariance(
            src_expr, src_genes, contaminated, dst_genes, top_k=100
        )


def test_renormalize_expression_rejects_invalid_inputs(sm: ModuleType) -> None:
    with pytest.raises(ValueError, match="target_umi"):
        sm.renormalize_expression_to_umi([1.0], ["A"], ["A"], 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        sm.renormalize_expression_to_umi([-0.1, 1.0], ["A", "B"], ["A", "B"], 1000.0)
    with pytest.raises(ValueError, match="finite"):
        sm.renormalize_expression_to_umi([float("nan"), 1.0], ["A", "B"], ["A", "B"], 1000.0)
    with pytest.raises(ValueError, match="zero overlapping"):
        sm.renormalize_expression_to_umi([1.0], ["A"], ["B"], 1000.0)
    with pytest.raises(ValueError, match="positive"):
        sm.renormalize_expression_to_umi([0.0, 0.0], ["A", "B"], ["A", "B"], 1000.0)


# ---------------------------------------------------------------------------
# 4. Gate 1 (10 tasks) & Gate 2/3 (240 tasks) Prompt Manifest Builders
# ---------------------------------------------------------------------------


def test_build_gate1_and_gate2_3_manifests_exact_counts_and_contracts(sm: ModuleType) -> None:
    controls_all, kg_sentences, mean_deltas = _make_synthetic_controls_and_artifacts(n_cells=10)

    g1_tasks = sm.build_gate1_tasks(controls_all, kg_sentences, mean_deltas)
    assert len(g1_tasks) == 10
    assert len({t["task_id"] for t in g1_tasks}) == 10
    assert sum(1 for t in g1_tasks if t["branch"] == "tahoe_native") == 5
    assert sum(1 for t in g1_tasks if t["branch"] == "k562_crispr") == 5

    for task in g1_tasks:
        prompt = task["turn_prompt"]
        assert prompt.startswith("<bos><|turn>user\n")
        assert prompt.endswith("<turn|>\n<|turn>model\n")
        assert PREAMBLE in prompt
        assert "<|think|>" not in prompt
        assert task["prompt_sha256"] == compute_prompt_sha256(prompt)
        if task["modality"] == "crispr_knockdown":
            assert "Gene knockdown:" in prompt
            assert "participates in cellular signaling" in prompt
        else:
            assert "Concentration: 0.5 uM" in prompt

    g23_tasks = sm.build_gate2_3_tasks(controls_all, kg_sentences, mean_deltas)
    assert len(g23_tasks) == 240
    assert len({t["task_id"] for t in g23_tasks}) == 240
    unique_keys = {
        (t["branch"], t["perturbation_name"], t["concentration_um"], t["cell_idx"])
        for t in g23_tasks
    }
    assert len(unique_keys) == 240

    # Verify exact component breakdown.
    g2_drugs = [
        t for t in g23_tasks if "gate2" in t["tags"] and t["modality"] == "small_molecule"
    ]
    g2_crispr = [
        t for t in g23_tasks if "gate2" in t["tags"] and t["modality"] == "crispr_knockdown"
    ]
    g3_only = [t for t in g23_tasks if t["tags"] == ["gate3"]]
    assert len(g2_drugs) == 180
    assert len(g2_crispr) == 12
    assert len(g3_only) == 48

    # Every one of the 6 Gate 3 perturbations must have exact cell_idx 0..9.
    expected_g3_groups = [
        ("tahoe_renorm", 0.5, "Imatinib"),
        ("tahoe_renorm", 0.5, "Vorinostat"),
        ("k562_crispr", None, "ABL1"),
        ("k562_crispr", None, "HDAC1"),
        ("tahoe_native", 0.5, "Imatinib"),
        ("tahoe_native", 0.5, "Erlotinib"),
    ]
    for br, conc, pert in expected_g3_groups:
        cell_idxs = sorted(
            t["cell_idx"]
            for t in g23_tasks
            if t["branch"] == br
            and t["concentration_um"] == conc
            and t["perturbation_name"] == pert
        )
        assert cell_idxs == list(range(10)), f"Incomplete 10-cell panel for {(br, conc, pert)}"


# ---------------------------------------------------------------------------
# 5. Stage 1 Token Validity & Gate 1 Fidelity Filter
# ---------------------------------------------------------------------------


def test_stage1_token_validity_and_gate1_engine_selection(sm: ModuleType) -> None:
    vocab = {"MYC", "TP53", "ABL1", "MT-CYB", "HDAC1"}

    clean = sm.evaluate_stage1_token_validity("+MYC -TP53 +MT-CYB -ABL1", vocab)
    assert clean["n_tokens"] == 4
    assert clean["syntax_valid_rate"] == 1.0
    assert clean["vocab_valid_rate"] == 1.0
    assert clean["n_up"] == 2 and clean["n_down"] == 2
    assert clean["up_fraction"] == 0.5
    assert not clean["is_empty"]

    mixed = sm.evaluate_stage1_token_validity("+MYC +FAKEGENE -tp53 garbage", vocab)
    assert mixed["n_tokens"] == 4
    assert mixed["syntax_valid_rate"] == 0.5  # +MYC and +FAKEGENE match syntax
    assert mixed["vocab_valid_rate"] == 0.25  # only +MYC is in vocab
    assert len(mixed["malformed_examples"]) == 3

    empty = sm.evaluate_stage1_token_validity("   ", vocab)
    assert empty["is_empty"]
    assert empty["syntax_valid_rate"] == 0.0
    assert empty["vocab_valid_rate"] == 0.0

    # Gate 1 engine selection: fast broken engine must be rejected by fidelity filter.
    good_recs = [
        {"task_id": f"t{i}", "raw_text": "+MYC -TP53 +ABL1 -HDAC1", "n_generated_tokens": 4}
        for i in range(10)
    ]
    bad_recs = [
        {"task_id": f"t{i}", "raw_text": "+MYC garbage +ABL1 -HDAC1", "n_generated_tokens": 4}
        for i in range(10)
    ]
    ref_tf = sm.evaluate_gate1_engine("transformers", good_recs, vocab, wall_time_sec=20.0)
    fast_vllm = sm.evaluate_gate1_engine(
        "vllm", good_recs, vocab, wall_time_sec=5.0, reference_summary=ref_tf
    )
    broken_sglang = sm.evaluate_gate1_engine(
        "sglang", bad_recs, vocab, wall_time_sec=1.0, reference_summary=ref_tf
    )
    assert ref_tf["passes_fidelity_filter"] is True
    assert fast_vllm["passes_fidelity_filter"] is True
    assert broken_sglang["passes_fidelity_filter"] is False

    decision = sm.select_gate1_winner(
        {"transformers": ref_tf, "vllm": fast_vllm, "sglang": broken_sglang}
    )
    assert decision["winner_engine"] == "vllm"
    assert decision["passing_engines"] == ["vllm", "transformers"]


# ---------------------------------------------------------------------------
# 6. Stage 1 Consensus Weights, XSum, XCos, and Robust Z-Score
# ---------------------------------------------------------------------------


def test_stage1_weights_consensus_xsum_xcos_and_robust_zscore(sm: ModuleType) -> None:
    vec = sm.stage1_to_weighted_vector(["A", "B", "C", "A"], ["D", "E", "F"])
    assert math.isclose(vec["A"], 1.0, rel_tol=1e-12)
    assert math.isclose(vec["B"], 1.0 / math.log2(3.0), rel_tol=1e-12)
    assert math.isclose(vec["C"], 0.5, rel_tol=1e-12)
    assert math.isclose(vec["D"], -1.0, rel_tol=1e-12)
    assert math.isclose(vec["F"], -0.5, rel_tol=1e-12)

    # Consensus averaging and directional stability pi.
    w_bar, pi = sm.aggregate_stage1_consensus(
        [
            (["G1", "G2"], ["G3"]),
            (["G1"], ["G2", "G3"]),
        ]
    )
    assert math.isclose(w_bar["G1"], 1.0, rel_tol=1e-12)
    assert math.isclose(pi["G1"], 1.0, rel_tol=1e-12)
    assert math.isclose(pi["G3"], 1.0, rel_tol=1e-12)
    assert math.isclose(pi["G2"], 0.0, rel_tol=1e-12)  # +1 and -1 cancel in sign sum
    tokens = sm.consensus_to_ranked_signed_tokens(w_bar)
    assert tokens[0] in {"+G1", "-G3"} and "+G1" in tokens and "-G3" in tokens

    # Sign-reversal invariance and bounds for XSum / XCos.
    q = {"G1": 1.0, "G2": 0.5, "G3": -1.0, "G4": -0.4}
    r = {"G1": 0.8, "G2": 0.2, "G3": -0.7, "G4": -0.3}
    r_neg = {k: -v for k, v in r.items()}
    assert math.isclose(sm.compute_xsum(q, r, top_n=10), -sm.compute_xsum(q, r_neg, top_n=10))
    assert math.isclose(sm.compute_xcos(q, r, top_n=10), -sm.compute_xcos(q, r_neg, top_n=10))
    assert math.isclose(sm.compute_xcos(q, q, top_n=10), 1.0, rel_tol=1e-9)
    assert -1.0 <= sm.compute_xcos(q, r_neg, top_n=10) <= 1.0
    assert sm.compute_xcos({}, r, top_n=10) == 0.0

    # Robust Z-score: degenerate MAD == 0 sparse vector fallback produces finite non-zero Z.
    sparse = np.array([0.0] * 20 + [2.0, 4.0, -3.0], dtype=np.float64)
    z_sparse = sm.robust_zscore(sparse)
    assert np.all(np.isfinite(z_sparse))
    assert z_sparse[-2] > z_sparse[-3] > 0.0 > z_sparse[-1]

    # Constant vector produces all zeros without NaN.
    z_const = sm.robust_zscore(np.full(10, 3.5))
    assert np.all(z_const == 0.0)


# ---------------------------------------------------------------------------
# 7. Adjustment #3: Pooled Szalai Viability/Stress Guardrail
# ---------------------------------------------------------------------------


def test_pooled_szalai_preserves_cross_concentration_stress_shift(sm: ModuleType) -> None:
    # Low-stress profiles at 0.5 uM vs elevated stress profiles at 1.0 uM.
    profiles: dict[str, dict[str, float]] = {}
    for i in range(15):
        profiles[f"tahoe_renorm__0.5uM::D{i}"] = {
            "DDIT3": 0.05 + 0.01 * (i % 3),
            "MKI67": 0.1,
            "GENE_BG": 1.0,
        }
        profiles[f"tahoe_renorm__1uM::D{i}"] = {
            "DDIT3": 0.8 + 0.01 * (i % 3),
            "ATF3": 0.7,
            "CDKN1A": 0.6,
            "MKI67": -0.7,
            "TOP2A": -0.6,
            "GENE_BG": 1.0,
        }

    pooled = sm.compute_pooled_szalai_scores(profiles)
    mean_z_05 = float(
        np.mean([pooled[f"tahoe_renorm__0.5uM::D{i}"]["viability_stress_score"] for i in range(15)])
    )
    mean_z_10 = float(
        np.mean([pooled[f"tahoe_renorm__1uM::D{i}"]["viability_stress_score"] for i in range(15)])
    )
    assert mean_z_10 > mean_z_05 + 1.0
    assert "+DDIT3" in pooled["tahoe_renorm__1uM::D0"]["stress_genes_triggered"]
    assert "-MKI67" in pooled["tahoe_renorm__1uM::D0"]["stress_genes_triggered"]


# ---------------------------------------------------------------------------
# 8. Adjustment #4: Gate 2 Unbiased 3-Pair MRR, 0.5 uM Tie-Break & k562 Audit
# ---------------------------------------------------------------------------


def test_gate2_unbiased_3pair_mrr_and_05uM_tie_break(sm: ModuleType) -> None:
    # Construct crisp orthogonal signatures:
    # - ABL1 & BCR both match Imatinib (rank 1)
    # - HDAC1 matches Vorinostat at rank 1
    # - MTOR matches Everolimus at rank 4 (behind 3 distractors)
    crispr_s1 = {
        "ABL1": {"G_ABL": 1.0, "G_BCR": 0.5},
        "BCR": {"G_ABL": 0.5, "G_BCR": 1.0},
        "HDAC1": {"G_HDAC": 1.0},
        "MTOR": {"G_MTOR": 1.0},
    }
    drugs_s1: dict[str, dict[str, float]] = {d.name: {"G_NOISE": 0.1} for d in sm.PILOT_DRUGS}
    drugs_s1["Imatinib"] = {"G_ABL": 1.0, "G_BCR": 1.0}
    drugs_s1["Vorinostat"] = {"G_HDAC": 1.0}
    drugs_s1["Everolimus"] = {"G_MTOR": 0.5}
    drugs_s1["Erlotinib"] = {"G_MTOR": 0.9}
    drugs_s1["Vemurafenib"] = {"G_MTOR": 0.8}
    drugs_s1["Trametinib"] = {"G_MTOR": 0.7}

    low_stress = {
        d.name: {"raw_cosine": 0.0, "viability_stress_score": 0.1, "stress_genes_triggered": []}
        for d in sm.PILOT_DRUGS
    }
    combo_05 = sm.evaluate_gate2_combo(
        crispr_s1,
        drugs_s1,
        branch="tahoe_renorm",
        concentration_um=0.5,
        crispr_stage2=crispr_s1,
        drug_stage2_15=drugs_s1,
        pooled_szalai_for_combo=low_stress,
    )
    s1 = combo_05["stage1_xsum"]
    assert s1["per_query"]["ABL1"]["rank"] == 1.0
    assert s1["per_query"]["BCR"]["rank"] == 1.0
    assert s1["per_query"]["HDAC1"]["rank"] == 1.0
    assert s1["per_query"]["MTOR"]["rank"] == 4.0

    # Verify NO double weighting of Imatinib:
    # mrr_3_pairs = mean([mean([1/1, 1/1]), 1/1, 1/4]) = (1 + 1 + 0.25) / 3 = 0.75
    # mrr_4_queries = (1 + 1 + 1 + 0.25) / 4 = 0.8125 (inflated by Imatinib double count!)
    assert math.isclose(s1["mrr_3_pairs"], 0.75, rel_tol=1e-12)
    assert math.isclose(s1["mrr_4_queries"], 0.8125, rel_tol=1e-12)
    assert s1["top3_hits_3_pairs"] == 2
    assert s1["top3_hits_4_queries"] == 3
    assert "stage2_xsum_diagnostic" in combo_05

    # Exact tie between 0.5 uM and 1.0 uM MUST break in favor of 0.5 uM.
    combo_10 = sm.evaluate_gate2_combo(
        crispr_s1,
        drugs_s1,
        branch="tahoe_renorm",
        concentration_um=1.0,
        pooled_szalai_for_combo=low_stress,
    )
    combo_sci_05 = sm.evaluate_gate2_combo(
        crispr_s1,
        drugs_s1,
        branch="sciplex_renorm",
        concentration_um=0.5,
        pooled_szalai_for_combo=low_stress,
    )
    decision = sm.select_gate2_winner(
        {
            "tahoe_renorm__1uM": combo_10,
            "sciplex_renorm__0.5uM": combo_sci_05,
            "tahoe_renorm__0.5uM": combo_05,
        }
    )
    assert decision["winner_key"] == "tahoe_renorm__0.5uM"
    assert decision["winner_concentration_um"] == 0.5
    assert decision["winner_branch"] == "tahoe_renorm"

    # Anomalous distractor stress must disqualify an otherwise equal/higher combo.
    toxic_stress = {
        d.name: {
            "raw_cosine": 0.9,
            "viability_stress_score": 3.5,
            "stress_genes_triggered": ["+DDIT3"],
        }
        for d in sm.PILOT_DRUGS
    }
    combo_toxic = sm.evaluate_gate2_combo(
        crispr_s1,
        drugs_s1,
        branch="tahoe_renorm",
        concentration_um=0.5,
        pooled_szalai_for_combo=toxic_stress,
    )
    decision_guard = sm.select_gate2_winner(
        {"tahoe_renorm__0.5uM": combo_toxic, "sciplex_renorm__0.5uM": combo_sci_05}
    )
    assert decision_guard["winner_key"] == "sciplex_renorm__0.5uM"

    # All-tied zero scores must give midrank 8.0 (chance expectation for 15 drugs), not 1.0.
    zero_drugs = {d.name: {} for d in sm.PILOT_DRUGS}
    tied_combo = sm.evaluate_gate2_combo(
        crispr_s1, zero_drugs, branch="tahoe_renorm", concentration_um=0.5
    )
    assert tied_combo["stage1_xsum"]["per_query"]["ABL1"]["rank"] == 8.0


def test_audit_k562_decoder_signs_with_real_fixture_decoder(sm: ModuleType) -> None:
    controls_all, _kg, mean_deltas = _make_synthetic_controls_and_artifacts(n_cells=3)
    k562_decoder = NumPyExpressionDecoder.from_dir(FIXTURES_DECODERS_DIR / "k562")
    k562_genes = controls_all["k562"]["genes"]

    # Build 3 synthetic generations using real k562 gene names.
    up_tokens = " ".join(f"+{g}" for g in k562_genes[:15])
    down_tokens = " ".join(f"-{g}" for g in k562_genes[15:30])
    records = [
        {"cell_idx": idx, "raw_text": f"{up_tokens} {down_tokens}", "error": None}
        for idx in range(3)
    ]
    audit = sm.audit_k562_decoder_signs(
        records, controls_all["k562"], k562_decoder, mean_deltas["k562"]
    )
    assert audit["n_generations"] == 3
    assert audit["total_up_checked"] == 45
    assert audit["total_down_checked"] == 45
    assert 0.0 <= audit["up_positive_fraction"] <= 1.0
    assert 0.0 <= audit["down_negative_fraction"] <= 1.0
    assert 0.0 <= audit["overall_sign_coherent_fraction"] <= 1.0
    assert audit["all_predicted_expr_non_negative"] is True
    assert audit["all_finite"] is True
    assert isinstance(audit["sign_inversion_detected"], bool)


# ---------------------------------------------------------------------------
# 9. Adjustment #5: Gate 3 max_new_tokens + Inclusive & Disjoint Stability
# ---------------------------------------------------------------------------


def test_gate3_max_new_tokens_rbo_and_inclusive_vs_disjoint_stability(sm: ModuleType) -> None:
    tok_rec = sm.compute_max_new_tokens_recommendation([400, 500, 600, 700, 800, 1000])
    assert tok_rec["n_samples"] == 6
    assert tok_rec["recommended_max_new_tokens"] % 256 == 0
    assert tok_rec["recommended_max_new_tokens"] >= math.ceil(tok_rec["p99"] * 1.25)

    tiny_rec = sm.compute_max_new_tokens_recommendation([10, 20, 30])
    assert tiny_rec["recommended_max_new_tokens"] == 256

    # RBO and signed Jaccard properties.
    list_a = [f"+G{i}" for i in range(60)]
    list_b = [f"-G{i}" for i in range(60)]
    assert math.isclose(sm.signed_jaccard(list_a, list_a, top_k=50), 1.0)
    assert sm.signed_jaccard(list_a, list_b, top_k=50) == 0.0
    assert math.isclose(sm.rank_biased_overlap(list_a, list_a, p=0.9, depth=50), 1.0)
    assert sm.rank_biased_overlap(list_a, list_b, p=0.9, depth=50) == 0.0
    assert sm.rank_biased_overlap([], [], p=0.9, depth=50) == 0.0

    # Top-rank swap must reduce RBO more than a bottom-rank swap.
    top_swap = [list_a[1], list_a[0], *list_a[2:]]
    bot_swap = [*list_a[:48], list_a[49], list_a[48], *list_a[50:]]
    assert sm.rank_biased_overlap(list_a, top_swap, p=0.9, depth=50) < sm.rank_biased_overlap(
        list_a, bot_swap, p=0.9, depth=50
    )

    # Identical replicates -> 1.0 stability in both inclusive & disjoint -> recommends n_repeats=3.
    core_up = [f"UP{i}" for i in range(60)]
    core_down = [f"DN{i}" for i in range(60)]
    perfect_reps = [(core_up, core_down) for _ in range(10)]
    stab_perfect = sm.evaluate_gate3_stability(perfect_reps)
    assert stab_perfect["inclusive"]["1"]["n_combinations"] == 10
    assert stab_perfect["inclusive"]["3"]["n_combinations"] == 120
    assert stab_perfect["inclusive"]["5"]["n_combinations"] == 252
    assert stab_perfect["disjoint"]["3"]["n_combinations"] == 120
    assert math.isclose(stab_perfect["inclusive"]["3"]["top50_rbo_09_mean"], 1.0, rel_tol=1e-9)
    assert math.isclose(stab_perfect["disjoint"]["3"]["top50_rbo_09_mean"], 1.0, rel_tol=1e-9)
    assert stab_perfect["recommended_n_repeats"] == 3

    # Noisy replicates: inclusive stability is inflated by overlap vs disjoint out-of-sample.
    rng = np.random.default_rng(7)
    noisy_reps: list[tuple[list[str], list[str]]] = []
    shared_head = [f"S{i}" for i in range(15)]
    for rep_i in range(10):
        perm = rng.permutation(shared_head).tolist()
        tail_up = [f"U_{rep_i}_{j}" for j in range(45)]
        tail_dn = [f"D_{rep_i}_{j}" for j in range(45)]
        noisy_reps.append((perm + tail_up, tail_dn))

    stab_noisy = sm.evaluate_gate3_stability(noisy_reps)
    assert (
        stab_noisy["disjoint"]["3"]["w_bar_pearson_mean"]
        < stab_noisy["inclusive"]["3"]["w_bar_pearson_mean"]
    )
    assert (
        stab_noisy["disjoint"]["5"]["top50_rbo_09_mean"]
        < stab_noisy["inclusive"]["5"]["top50_rbo_09_mean"]
    )
    assert stab_noisy["recommended_n_repeats"] == 5


# ---------------------------------------------------------------------------
# 10. Adjustment #6: End-to-End Offline --stage analyze CLI & run_cpu_analysis
# ---------------------------------------------------------------------------


def test_offline_stage_analyze_end_to_end_zero_modal(sm: ModuleType, tmp_path: Path) -> None:
    controls_all, kg_sentences, mean_deltas = _make_synthetic_controls_and_artifacts(n_cells=10)

    # Stage a self-contained offline artifacts directory using real S1A decoder fixtures.
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    (artifacts_dir / "controls_sample.json").write_text(
        json.dumps(controls_all), encoding="utf-8"
    )
    (artifacts_dir / "kg_sentences.json").write_text(
        json.dumps(kg_sentences), encoding="utf-8"
    )
    for dec_name, src_fixture in (("tahoe", "tahoe"), ("sciplex", "tahoe"), ("k562", "k562")):
        dec_dir = artifacts_dir / "decoders" / dec_name
        dec_dir.mkdir(parents=True)
        shutil.copy2(FIXTURES_DECODERS_DIR / src_fixture / "config.json", dec_dir / "config.json")
        shutil.copy2(
            FIXTURES_DECODERS_DIR / src_fixture / "model.safetensors",
            dec_dir / "model.safetensors",
        )
        (dec_dir / "mean_delta_global.json").write_text(
            json.dumps(mean_deltas[dec_name]), encoding="utf-8"
        )

    # Build synthetic cached GPU outputs for Gate 1 and Gate 2/3.
    input_dir = tmp_path / "cache"
    input_dir.mkdir()
    g1_tasks = sm.build_gate1_tasks(controls_all, kg_sentences, mean_deltas)
    g1_payload = {
        "engines": {
            "transformers": {
                "wall_time_sec": 12.0,
                "records": [
                    {
                        "task_id": t["task_id"],
                        "raw_text": "+ABL1 +MYC -HDAC1 -MTOR",
                        "n_generated_tokens": 4,
                        "latency_sec": 1.2,
                        "error": None,
                    }
                    for t in g1_tasks
                ],
            }
        }
    }
    (input_dir / "gate1_results.json").write_text(json.dumps(g1_payload), encoding="utf-8")

    g23_tasks = sm.build_gate2_3_tasks(controls_all, kg_sentences, mean_deltas)
    sig_by_name = {
        "ABL1": "+GENE000 +GENE001 -GENE002 -GENE003",
        "BCR": "+GENE000 +GENE001 -GENE002 -GENE003",
        "Imatinib": "+GENE000 +GENE001 -GENE002 -GENE003",
        "HDAC1": "+GENE010 +GENE011 -GENE012 -GENE013",
        "Vorinostat": "+GENE010 +GENE011 -GENE012 -GENE013",
        "MTOR": "+GENE020 +GENE021 -GENE022 -GENE023",
        "Everolimus": "+GENE020 +GENE021 -GENE022 -GENE023",
    }
    lines: list[str] = []
    for task in g23_tasks:
        raw_text = sig_by_name.get(
            task["perturbation_name"], "+GENE040 +GENE041 -GENE042 -GENE043"
        )
        rec = {
            "task_id": task["task_id"],
            "tags": task["tags"],
            "branch": task["branch"],
            "context_id": task["context_id"],
            "decoder_name": task["decoder_name"],
            "perturbation_name": task["perturbation_name"],
            "modality": task["modality"],
            "concentration_um": task["concentration_um"],
            "cell_idx": task["cell_idx"],
            "seed": task["seed"],
            "prompt_sha256": task["prompt_sha256"],
            "raw_text": raw_text,
            "n_generated_tokens": 400 + int(task["cell_idx"]) * 10,
            "finish_reason": "stop",
            "latency_sec": 0.5,
            "error": None,
        }
        lines.append(json.dumps(rec))
    (input_dir / "gate2_3_results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_path = tmp_path / "benchmarks" / "s1b_test.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--stage",
            "analyze",
            "--input-dir",
            str(input_dir),
            "--output",
            str(out_path),
            "--artifacts-dir",
            str(artifacts_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert out_path.exists()

    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["provenance"]["model_revision"] == sm.MODEL_REVISION
    assert report["gate1"]["decision"]["winner_engine"] == "transformers"
    assert report["gate2"]["decision"]["winner_key"] == "tahoe_renorm__0.5uM"
    assert report["gate2"]["pooled_szalai_stage1_n_profiles"] == 60
    assert report["gate2"]["k562_stage2_sign_audit"]["n_generations"] == 26
    assert report["gate3"]["token_lengths_overall"]["n_samples"] == 240
    assert len(report["gate3"]["stability_by_perturbation"]) == 6
    assert report["gate3"]["n_repeats_decision"]["recommended_n_repeats"] == 3


# ---------------------------------------------------------------------------
# 11. Modal Runner Pure-CPU Helpers: Pre-Tokenization, Padding, Trimming & Resume
# ---------------------------------------------------------------------------


def test_no_modal_secret_and_modal_volume_names(sm: ModuleType) -> None:
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "modal.Secret" not in source
    assert "huggingface-secret" not in source
    assert sm.HF_CACHE_VOLUME_NAME == "phenocel-hf-cache"
    assert sm.STAGING_VOLUME_NAME == "phenocel-index-staging"
    assert sm.MODEL_LOCAL_DIR == "/cache/hf/cellgemma-e4b"


def test_validate_pretokenized_ids_and_pretokenize_tasks(sm: ModuleType) -> None:
    assert sm.validate_pretokenized_ids([2, 105, 42, 106], bos_token_id=2) == [2, 105, 42, 106]

    # Rejects double <bos>.
    with pytest.raises(ValueError, match="Double <bos>"):
        sm.validate_pretokenized_ids([2, 2, 105, 42], bos_token_id=2)

    # Rejects missing leading <bos>.
    with pytest.raises(ValueError, match="must begin with bos_token_id"):
        sm.validate_pretokenized_ids([105, 42, 106], bos_token_id=2)

    # Rejects too-short sequences or invalid bos_token_id.
    with pytest.raises(ValueError, match="at least 2 tokens"):
        sm.validate_pretokenized_ids([2], bos_token_id=2)
    with pytest.raises(ValueError, match="Invalid bos_token_id"):
        sm.validate_pretokenized_ids([2, 105], bos_token_id=None)

    class _FakeTokenizer:
        bos_token_id = 2
        eos_token_id = 1
        pad_token_id = 0

        def __init__(self, *, double_bos: bool = False) -> None:
            self.double_bos = double_bos
            self.calls: list[tuple[str, bool]] = []

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 106 if tok == "<turn|>" else -1

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            self.calls.append((text, add_special_tokens))
            if self.double_bos:
                return [2, 2, 105, 50]
            return [2, 105, 50, 106]

    tok = _FakeTokenizer()
    tasks = [{"turn_prompt": "<bos><|turn>user\nhi<turn|>\n<|turn>model\n"}]
    ids_list, tok_info = sm._pretokenize_tasks(tasks, tok)
    assert ids_list == [[2, 105, 50, 106]]
    assert tok.calls == [(tasks[0]["turn_prompt"], False)]
    assert tok_info["stop_token_ids"] == [1, 106]
    assert tok_info["pad_token_id"] == 0

    bad_tok = _FakeTokenizer(double_bos=True)
    with pytest.raises(ValueError, match="Double <bos>"):
        sm._pretokenize_tasks(tasks, bad_tok)


def test_left_padded_batch_and_trim_generated_token_ids(sm: ModuleType) -> None:
    padded, mask = sm.build_left_padded_batch([[2, 10, 11], [2, 20, 21, 22, 23]], pad_token_id=0)
    assert padded == [[0, 0, 2, 10, 11], [2, 20, 21, 22, 23]]
    assert mask == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]

    # Stops cleanly at <turn|> (106), strips subsequent pads, counts generated tokens incl. stop.
    decode_ids, gen_count, reason = sm.trim_generated_token_ids(
        [301, 302, 303, 106, 0, 0],
        stop_token_ids={1, 106},
        pad_token_id=0,
        max_new_tokens=16,
    )
    assert decode_ids == [301, 302, 303]
    assert gen_count == 4
    assert reason == "eos_or_eot"

    # Reached max_new_tokens without hitting stop token -> finish_reason="length".
    decode_ids2, gen_count2, reason2 = sm.trim_generated_token_ids(
        [301, 302, 303, 304],
        stop_token_ids={1, 106},
        pad_token_id=0,
        max_new_tokens=4,
    )
    assert decode_ids2 == [301, 302, 303, 304]
    assert gen_count2 == 4
    assert reason2 == "length"


def test_checkpoint_resume_chunking_stage_and_rate_limit_helpers(
    sm: ModuleType, tmp_path: Path
) -> None:
    assert sm.iter_chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    with pytest.raises(ValueError, match="chunk_size"):
        sm.iter_chunks([1, 2], 0)

    ckpt = tmp_path / "gate2_3_results.jsonl"
    ckpt.write_text(
        "\n".join(
            [
                json.dumps({"prompt_sha256": "aaa", "raw_text": "+MYC", "error": None}),
                json.dumps({"prompt_sha256": "bbb", "raw_text": "", "error": "OOM"}),
                "{truncated-corrupt-line",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    done = sm.load_completed_prompt_hashes(ckpt)
    assert done == {"aaa"}  # errored & corrupt lines must be retried on resume

    tasks = [
        {"task_id": "t1", "prompt_sha256": "aaa"},
        {"task_id": "t2", "prompt_sha256": "bbb"},
        {"task_id": "t3", "prompt_sha256": "ccc"},
    ]
    pending = sm.filter_pending_tasks(tasks, done)
    assert [t["task_id"] for t in pending] == ["t2", "t3"]

    assert sm.normalize_modal_stage("cache-weights") == "cache"
    assert sm.normalize_modal_stage("cache") == "cache"
    assert sm.normalize_modal_stage("gate2-3") == "gate2_3"
    assert sm.normalize_modal_stage("gate2_3") == "gate2_3"
    assert sm.normalize_modal_stage("analyze") == "analyze"
    with pytest.raises(ValueError, match="Unsupported stage"):
        sm.normalize_modal_stage("invalid_stage")

    assert sm.parse_engine_list("transformers, vllm, sglang, vllm") == [
        "transformers",
        "vllm",
        "sglang",
    ]
    with pytest.raises(ValueError, match="Unsupported engine"):
        sm.parse_engine_list("transformers,unknown")

    class _FakeResp:
        status_code = 429

    class _FakeHTTPErr(Exception):
        response = _FakeResp()

    assert sm.is_hf_rate_limit_error(_FakeHTTPErr("rate limited")) is True
    assert sm.is_hf_rate_limit_error(RuntimeError("HTTP 429 Too Many Requests")) is True
    assert sm.is_hf_rate_limit_error(RuntimeError("Connection reset")) is False
