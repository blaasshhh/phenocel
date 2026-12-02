"""Unit tests for the CellGemma Stage 1 prompt contract, schemas, and Zero-PyTorch DAG."""

from __future__ import annotations

import ast
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from phenocel.inference import (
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
from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    RESEARCH_USE_ONLY_NOTICE,
    MatchResult,
    PerturbationPrediction,
    PerturbationSpec,
    ProvenanceBlock,
    ToxicityAlert,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "phenocel"

EXPECTED_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def _sample_provenance(**overrides: object) -> ProvenanceBlock:
    defaults: dict[str, object] = {
        "model_revision": "6212145e0131d3744171739ea5232afc6aaa7c76",
        "context_id": "tahoe_solid",
        "decoder_name": "tahoe",
        "backend_type": "null",
        "quantization": "bf16",
        "domain_status": "in_distribution",
        "n_repeats": 3,
    }
    defaults.update(overrides)
    return ProvenanceBlock(**defaults)  # type: ignore[arg-type]


def _sample_toxicity() -> ToxicityAlert:
    return ToxicityAlert(
        viability_stress_score=0.12,
        severity="none",
        is_pan_toxic_confounder=False,
        stress_genes_triggered=[],
        advisory_note="No pan-toxic transcriptional signature detected.",
    )


def test_verbatim_preamble_matches_official_contract() -> None:
    assert PREAMBLE == EXPECTED_PREAMBLE


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.5, "0.5 uM"),
        (0.05, "0.05 uM"),
        (1.0, "1 uM"),
        (10.0, "10 uM"),
        (0.0001, "0.0001 uM"),
        (100.0, "100 uM"),
        (1e-6, "0.000001 uM"),
    ],
)
def test_format_concentration_um_clean_decimals(value: float, expected: str) -> None:
    assert format_concentration_um(value) == expected


@pytest.mark.parametrize("bad_value", [0.0, -0.5, math.nan, math.inf, -math.inf, True])
def test_format_concentration_um_rejects_invalid_values(bad_value: float) -> None:
    with pytest.raises(ValueError):
        format_concentration_um(bad_value)


def test_compute_mean_shift_baseline_formula_and_validation() -> None:
    genes = ["myc", "EGFR", "TP53", "HBG2"]
    ctrl = np.array([1.0, 0.2, 0.0, 0.5], dtype=np.float32)
    mean_delta = {"MYC": 0.25, "egfr": -0.5, "TP53": -0.1, "HBG2": 0.0}

    baseline = compute_mean_shift_baseline(ctrl, genes, mean_delta)
    assert baseline.dtype == np.float32
    np.testing.assert_allclose(baseline, np.array([1.25, 0.0, 0.0, 0.5], dtype=np.float32))

    with pytest.raises(KeyError):
        compute_mean_shift_baseline(ctrl, genes, {"MYC": 0.1})
    with pytest.raises(ValueError):
        compute_mean_shift_baseline(ctrl.reshape(2, 2), genes, mean_delta)
    with pytest.raises(ValueError):
        compute_mean_shift_baseline(ctrl[:2], genes, mean_delta)


def test_format_top_genes_filters_positive_sorts_desc_and_caps_at_1000() -> None:
    genes = [f"g{i}" for i in range(1200)]
    expr = np.linspace(-5.0, 10.0, 1200, dtype=np.float32)
    formatted = format_top_genes(expr, genes, k=1000)
    tokens = formatted.split()
    assert len(tokens) == 800  # exactly 800 strictly > 0 values out of 1200
    assert tokens[0] == "G1199"
    assert tokens[-1] == "G400"

    all_pos = np.arange(1, 1201, dtype=np.float32)
    capped = format_top_genes(all_pos, genes, k=1000).split()
    assert len(capped) == 1000
    assert capped[0] == "G1199"
    assert capped[-1] == "G200"

    with pytest.raises(ValueError):
        format_top_genes(all_pos, genes, k=0)


def test_wrap_gemma4_turn_exact_template_and_forbidden_tokens() -> None:
    body = "hello world"
    wrapped = wrap_gemma4_turn(body)
    assert wrapped == "<bos><|turn>user\nhello world<turn|>\n<|turn>model\n"
    assert "<|think|>" not in wrapped

    for forbidden in ("<|think|>", "<bos>", "<|turn>", "<turn|>"):
        with pytest.raises(ValueError):
            wrap_gemma4_turn(f"prefix {forbidden} suffix")


def test_prompt_builder_exact_structure_for_small_molecule() -> None:
    spec = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="Panobinostat",
        smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um=0.5,
    )
    genes = ["egfr", "MYC", "GAPDH", "HBG2"]
    ctrl = np.array([0.895, 0.5, 2.1, 0.0], dtype=np.float32)
    baseline = np.array([0.9, 0.7, 2.0, 0.1], dtype=np.float32)

    builder = PromptBuilder()
    body = builder.build_body(spec, genes, ctrl, baseline)
    expected_body = (
        f"{EXPECTED_PREAMBLE}\n\n"
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM\n\n"
        "Source: GAPDH EGFR MYC\n\n"
        "Mean Global prediction: GAPDH EGFR MYC HBG2\n"
        "Target: "
    )
    assert body == expected_body
    assert body.endswith("\nTarget: ")

    turn_prompt, digest = builder.build_with_hash(spec, genes, ctrl, baseline)
    assert turn_prompt == f"<bos><|turn>user\n{expected_body}<turn|>\n<|turn>model\n"
    assert digest == compute_prompt_sha256(turn_prompt)
    assert digest == hashlib.sha256(turn_prompt.encode("utf-8")).hexdigest()
    assert len(digest) == 64


def test_format_perturbation_text_crispr_knockdown_requires_kg_sentence() -> None:
    spec = PerturbationSpec(
        modality="crispr_knockdown",
        context_id="k562_aligned",
        decoder_name="k562",
        gene_symbol="myc",
    )
    kg = {"MYC": "MYC encodes a nuclear phosphoprotein transcription factor."}
    assert (
        format_perturbation_text(spec, kg_sentences=kg)
        == "Gene knockdown: MYC encodes a nuclear phosphoprotein transcription factor."
    )

    with pytest.raises(ValueError):
        format_perturbation_text(spec, kg_sentences=None)
    with pytest.raises(KeyError):
        format_perturbation_text(spec, kg_sentences={"TP53": "Tumor suppressor."})
    with pytest.raises(ValueError):
        format_perturbation_text(spec, kg_sentences={"MYC": "   "})
    with pytest.raises(ValueError):
        format_perturbation_text(spec, kg_sentences={"MYC": "MYC"})


def test_format_perturbation_text_cytokine_handles_prefix_without_duplication() -> None:
    spec = PerturbationSpec(
        modality="cytokine",
        context_id="tahoe_solid",
        decoder_name="parse",
        gene_symbol="ifng",
    )
    kg_with_newline_prefix = {"IFNG": "IFNG\nInterferon gamma is a type II interferon."}
    assert (
        format_perturbation_text(spec, kg_sentences=kg_with_newline_prefix)
        == "IFNG\nInterferon gamma is a type II interferon."
    )

    kg_with_space_prefix = {"IFNG": "IFNG encodes interferon gamma."}
    assert (
        format_perturbation_text(spec, kg_sentences=kg_with_space_prefix)
        == "IFNG encodes interferon gamma."
    )

    kg_without_prefix = {"IFNG": "Type II interferon produced by T cells and NK cells."}
    assert (
        format_perturbation_text(spec, kg_sentences=kg_without_prefix)
        == "IFNG\nType II interferon produced by T cells and NK cells."
    )

    with pytest.raises(ValueError):
        format_perturbation_text(spec, kg_sentences={"IFNG": "IFNG"})


def test_format_perturbation_text_clinical_and_combinatorial() -> None:
    clinical_spec = PerturbationSpec(
        modality="clinical",
        context_id="tahoe_solid",
        decoder_name="tisch",
        treatment_name="Anti-PD1 checkpoint blockade",
    )
    assert format_perturbation_text(clinical_spec) == "Anti-PD1 checkpoint blockade"

    combo_spec = PerturbationSpec(
        modality="combinatorial",
        context_id="k562_aligned",
        decoder_name="norman",
        components=[
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="norman",
                gene_symbol="CEBPE",
            ),
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="norman",
                gene_symbol="KLF1",
            ),
        ],
    )
    kg = {
        "CEBPE": "CEBPE regulates myeloid differentiation.",
        "KLF1": "KLF1 is an erythroid transcription factor.",
    }
    combo_text = format_perturbation_text(combo_spec, kg_sentences=kg)
    assert combo_text == (
        "Gene knockdown: CEBPE regulates myeloid differentiation.\n"
        "Gene knockdown: KLF1 is an erythroid transcription factor."
    )
    assert "\n\n" not in combo_text


def test_parse_stage1_genes_preserves_order_normalizes_and_filters_oov() -> None:
    vocab = {"MYC": 0, "EGFR": 1, "TP53": 2, "VIM": 3}
    raw = "+myc +UNKNOWN -egfr + - +MYC BARE +tp53 -VIM -OOV"
    up, down = parse_stage1_genes(raw, vocab)
    assert up == ["MYC", "MYC", "TP53"]
    assert down == ["EGFR", "VIM"]

    up_set, down_set = parse_stage1_genes(raw, {"myc", "egfr", "tp53", "vim"})
    assert up_set == up
    assert down_set == down


def test_schemas_guardrails_and_immutability() -> None:
    prov_bf16 = _sample_provenance(quantization="bf16")
    assert prov_bf16.cell_lineage == CONTEXT_LINEAGE_MAP["tahoe_solid"]
    assert prov_bf16.precision_warning is None
    assert prov_bf16.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE

    prov_nf4 = _sample_provenance(quantization="nf4", context_id="k562_aligned")
    assert prov_nf4.cell_lineage == CONTEXT_LINEAGE_MAP["k562_aligned"]
    assert prov_nf4.precision_warning is not None
    assert "nf4" in prov_nf4.precision_warning

    with pytest.raises(ValidationError):
        prov_bf16.n_repeats = 5  # type: ignore[misc]
    with pytest.raises(ValidationError):
        _sample_provenance(unknown_extra_field=123)
    with pytest.raises(ValidationError):
        _sample_provenance(research_use_only_notice="   ")
    with pytest.raises(ValidationError):
        _sample_provenance(prompt_sha256="not-a-sha256")
    with pytest.raises(ValidationError):
        ToxicityAlert(
            viability_stress_score=float("nan"),
            severity="none",
            is_pan_toxic_confounder=False,
            advisory_note="ok",
        )

    # Nested combinatorial specs must be rejected.
    atom_a = PerturbationSpec(
        modality="crispr_knockdown",
        context_id="k562_aligned",
        decoder_name="k562",
        gene_symbol="MYC",
    )
    atom_b = PerturbationSpec(
        modality="crispr_knockdown",
        context_id="k562_aligned",
        decoder_name="k562",
        gene_symbol="HDAC1",
    )
    inner_combo = PerturbationSpec(
        modality="combinatorial",
        context_id="k562_aligned",
        decoder_name="k562",
        components=[atom_a, atom_b],
    )
    with pytest.raises(ValidationError):
        PerturbationSpec(
            modality="combinatorial",
            context_id="k562_aligned",
            decoder_name="k562",
            components=[inner_combo, atom_a],
        )

    # Vector alignment and non-negative predicted_expr in PerturbationPrediction.
    with pytest.raises(ValidationError):
        PerturbationPrediction(
            spec=atom_a,
            stage1_up=["MYC"],
            stage1_down=[],
            genes=["MYC", "HDAC1"],
            predicted_lfc=[0.1, -0.2],
            predicted_expr=[0.5, -0.01],
            n_repeats=1,
            provenance=prov_bf16,
            toxicity=_sample_toxicity(),
        )

    # Single-line validation rejects embedded newlines in PerturbationSpec text fields.
    with pytest.raises(ValidationError):
        PerturbationSpec(
            modality="small_molecule",
            context_id="tahoe_solid",
            decoder_name="tahoe",
            drug_name="Bad\nDrug",
            smiles="CCO",
            concentration_um=0.5,
        )

    # int8 quantization also auto-populates precision_warning.
    prov_int8 = _sample_provenance(quantization="int8")
    assert prov_int8.precision_warning is not None
    assert "int8" in prov_int8.precision_warning

    # MatchResult bounds (XCos in [-1, 1], tau in [-100, 100], non-blank optional metadata).
    match = MatchResult(
        perturbation_id="drug_001",
        name="Imatinib",
        modality="small_molecule",
        context_id="k562_aligned",
        concentration_um=0.5,
        stage1_xcos=0.72,
        stage2_xcos=0.65,
        tau_score=94.5,
        promiscuity_score=0.04,
        viability_stress_score=0.2,
        toxicity_alert=_sample_toxicity(),
        moa="BCR-ABL kinase inhibitor",
        clinical_phase="Launched",
        provenance=prov_bf16,
    )
    assert match.stage1_xcos == 0.72
    with pytest.raises(ValidationError):
        MatchResult(
            perturbation_id="drug_002",
            name="OutOfBounds",
            modality="small_molecule",
            context_id="k562_aligned",
            stage1_xcos=1.5,
            tau_score=10.0,
            promiscuity_score=0.05,
            viability_stress_score=0.0,
            toxicity_alert=_sample_toxicity(),
            provenance=prov_bf16,
        )
    with pytest.raises(ValidationError):
        MatchResult(
            perturbation_id="drug_003",
            name="BlankMoA",
            modality="small_molecule",
            context_id="k562_aligned",
            tau_score=10.0,
            promiscuity_score=0.05,
            viability_stress_score=0.0,
            toxicity_alert=_sample_toxicity(),
            moa="   ",
            provenance=prov_bf16,
        )


def test_non_finite_expression_inputs_rejected() -> None:
    genes = ["MYC", "EGFR"]
    ctrl = np.array([1.0, 0.5], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        compute_mean_shift_baseline(ctrl, genes, {"MYC": float("nan"), "EGFR": 0.1})
    with pytest.raises(ValueError, match="finite"):
        format_top_genes(np.array([1.0, float("inf")], dtype=np.float32), genes)


def test_zero_pytorch_ast_and_dag_boundaries() -> None:
    forbidden_top_level = {"torch", "transformers"}
    for py_file in SRC_ROOT.rglob("*.py"):
        rel = py_file.relative_to(SRC_ROOT).as_posix()
        if rel == "inference/backends/local_hf.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden_top_level, (
                        f"Forbidden import {alias.name!r} in {rel}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden_top_level, (
                    f"Forbidden import from {node.module!r} in {rel}"
                )

    # schemas.py sits at the bottom of the DAG: no internal phenocel.* or numpy/scipy imports.
    schemas_tree = ast.parse((SRC_ROOT / "schemas.py").read_text(encoding="utf-8"))
    for node in ast.walk(schemas_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"phenocel", "numpy", "scipy", "httpx"}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "Relative imports are forbidden in schemas.py"
            if node.module is not None:
                assert node.module.split(".")[0] not in {"phenocel", "numpy", "scipy", "httpx"}

    # Clean subprocess runtime check: importing phenocel & phenocel.inference never imports torch.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, phenocel, phenocel.inference; "
                "assert 'torch' not in sys.modules, 'torch imported at top level'; "
                "assert 'transformers' not in sys.modules, 'transformers imported at top level'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
