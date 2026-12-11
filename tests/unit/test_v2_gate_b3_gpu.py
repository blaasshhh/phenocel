"""Offline Zero-GPU / Zero-Modal / Zero-Network unit tests for ``scripts/run_v2_gate_b3_gpu.py``."""

from __future__ import annotations

import ast
import importlib.util
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

UNIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNIT_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UNIT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_v2_gate_b3_gpu as b3  # noqa: E402

from phenocel.inference.prompt_builder import (  # noqa: E402
    PromptBuilder,
    compute_mean_shift_baseline,
    compute_prompt_sha256,
    format_top_genes,
    wrap_gemma4_turn,
)
from phenocel.schemas import PerturbationSpec  # noqa: E402

HAS_RDKIT: bool = importlib.util.find_spec("rdkit") is not None


def _collect_all_json_keys(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _collect_all_json_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            keys |= _collect_all_json_keys(item)
    return keys


# ---------------------------------------------------------------------------
# 1. AST Hygiene, Modal 1.7.0 Contract, Zero Heavy Top-Level Imports, LF-Only
# ---------------------------------------------------------------------------


def test_run_v2_gate_b3_ast_modal170_zero_heavy_imports_and_lf() -> None:
    """Enforce Modal 1.7.0, Zero-heavy-top-level-import, no abs-expr Pearson, and LF invariants."""
    script_path = SCRIPTS_DIR / "run_v2_gate_b3_gpu.py"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF line endings found in scripts/run_v2_gate_b3_gpu.py"
    assert b"\r\n" not in Path(__file__).read_bytes(), (
        "CRLF line endings found in tests/unit/test_v2_gate_b3_gpu.py"
    )

    source = raw_bytes.decode("utf-8")
    tree = ast.parse(source, filename=str(script_path))

    # 1. NO `from __future__ import annotations` anywhere (modal==1.7.0 invariant).
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            imported = {alias.name for alias in node.names}
            assert "annotations" not in imported, (
                "from __future__ import annotations is strictly forbidden in Modal 1.7.0 scripts"
            )

    # 2. NO float annotation on modal.parameter(...) fields.
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Attribute) and func.attr == "parameter":
                ann_src = ast.unparse(node.annotation)
                assert "float" not in ann_src, (
                    f"modal.parameter() cannot use float annotation (got {ann_src!r})"
                )

    # 3. ZERO unconditional top-level imports of heavy/host-only libraries.
    forbidden_top = {
        "torch",
        "transformers",
        "vllm",
        "modal",
        "h5py",
        "rdkit",
        "duckdb",
        "pandas",
        "sklearn",
        "scanpy",
        "anndata",
        "phenocel",
        "pyarrow",
        "scipy",
        "huggingface_hub",
        "httpx",
        "run_v2_gates_cpu",
        "run_v2_gates_gpu",
        "run_benchmarks",
    }
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_top, f"Forbidden top-level import: {alias.name}"
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            root = stmt.module.split(".")[0]
            assert root not in forbidden_top, f"Forbidden top-level import: {stmt.module}"

    # 4. ZERO absolute-expression Pearson function names or JSON key literals.
    forbidden_substrings = (
        "absolute_expression_pearson",
        "abs_expr_pearson",
        "global_abs_pearson",
        "pred_expr_pearson",
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lname = node.name.lower()
            for bad in forbidden_substrings:
                assert bad not in lname, f"Forbidden absolute-expression helper: {node.name}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lval = node.value.lower()
            for bad in forbidden_substrings:
                assert bad not in lval, f"Forbidden absolute-expression key/literal: {node.value}"

    # 5. Clean runtime import in a fresh subprocess leaks ZERO heavy modules.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
                "import run_v2_gate_b3_gpu; "
                "bad = [m for m in ('torch','transformers','vllm','h5py','rdkit','duckdb',"
                "'pandas','sklearn','scanpy','anndata','phenocel','pyarrow','scipy',"
                "'huggingface_hub','httpx') "
                "if m in sys.modules]; "
                "assert not bad, f'Leaked top-level imports: {bad}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# 2. Exact Prompt & SHA-256 Parity (Named vs COMPOUND_001 with Identical SMILES)
# ---------------------------------------------------------------------------


def test_named_and_compound_001_prompt_sha256_parity() -> None:
    """Verify bit-exact parity against PromptBuilder & wrap_gemma4_turn for both branches."""
    genes = tuple(f"G{i:03d}" for i in range(30))
    ctrl = np.linspace(0.4, 3.5, len(genes), dtype=np.float32)
    base = compute_mean_shift_baseline(ctrl, genes, {g: 0.02 for g in genes})
    templates = {
        "preamble": b3.PREAMBLE,
        "cell_templates": {
            "tahoe_native_0": {
                "source_genes": format_top_genes(ctrl, genes, k=1000),
                "baseline_genes": format_top_genes(base, genes, k=1000),
            }
        },
    }
    smiles = "CC(C)C[C@H](NC(=O)[C@H](Cc1ccccc1)NC(=O)c1cnccn1)B(O)O"
    pb = PromptBuilder(kg_sentences={})

    spec_named = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="bortezomib",
        smiles=smiles,
        concentration_um=0.5,
    )
    spec_anon = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="COMPOUND_001",
        smiles=smiles,
        concentration_um=0.5,
    )
    p_named, sha_named = pb.build_with_hash(spec_named, genes, ctrl, base)
    p_anon, sha_anon = pb.build_with_hash(spec_anon, genes, ctrl, base)
    assert sha_named != sha_anon
    assert f"Drug SMILES: {smiles}\nConcentration: 0.5 uM" in p_named
    assert f"Drug name: COMPOUND_001\nDrug SMILES: {smiles}\nConcentration: 0.5 uM" in p_anon
    assert "bortezomib" not in p_anon.lower()

    for label, prompt_name, exp_prompt, exp_sha in (
        ("named", "bortezomib", p_named, sha_named),
        ("anon_compound_001", "COMPOUND_001", p_anon, sha_anon),
    ):
        task = {
            "task_id": f"b3|{label}|bortezomib|r0",
            "modality": "small_molecule",
            "prompt_drug_name": prompt_name,
            "smiles": smiles,
            "concentration_um": 0.5,
            "template_key": "tahoe_native_0",
            "prompt_sha256": exp_sha,
        }
        rebuilt = b3.reconstruct_turn_prompt(task, templates, verify_sha256=True)
        assert rebuilt == exp_prompt
        body = exp_prompt.removeprefix("<bos><|turn>user\n").removesuffix("<turn|>\n<|turn>model\n")
        assert wrap_gemma4_turn(body) == rebuilt
        assert compute_prompt_sha256(rebuilt) == exp_sha


# ---------------------------------------------------------------------------
# 3. RDKit Desalted InChIKey-14 Unseen Selection & Deterministic Fallback
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_RDKIT, reason="rdkit required for InChIKey-14 collision fallback test")
def test_select_unseen_panel_drugs_detects_collision_and_substitutes_deterministically() -> None:
    """Verify desalted InChIKey-14 collision triggers deterministic fallback with provenance."""
    # Aspirin (BSYNRYMUTXBXSQ) collides via salt form; caffeine (RYYVLZVUVIJVGH) is clean;
    # ibuprofen (HEFNNWSXXWATRW) is clean fallback.
    aspirin_ik14 = b3._compute_desalted_inchikey14("CC(=O)Oc1ccccc1C(=O)O")
    assert aspirin_ik14 == "BSYNRYMUTXBXSQ"
    # Verify salt form produces exact same desalted InChIKey-14!
    aspirin_salt_ik14 = b3._compute_desalted_inchikey14("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert aspirin_salt_ik14 == aspirin_ik14

    catalog_rows = [
        {
            "perturbation_id": "p_asp",
            "drug_name": "aspirin-sodium",
            "broad_pert_iname": "aspirin-sodium",
            "smiles_canonical": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]",
            "inchikey": "DUMMY-KEY",
            "clinical_phase": "Launched",
            "inclusion_tier": "core_clinical",
            "qc_incompatible": False,
            "disease_area": "cardiology",
            "moa": "cyclooxygenase inhibitor",
            "broad_id": "BRD-1",
        },
        {
            "perturbation_id": "p_caf",
            "drug_name": "caffeine",
            "broad_pert_iname": "caffeine",
            "smiles_canonical": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
            "inchikey": "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
            "clinical_phase": "Launched",
            "inclusion_tier": "core_clinical",
            "qc_incompatible": False,
            "disease_area": "neurology/psychiatry",
            "moa": "adenosine receptor antagonist",
            "broad_id": "BRD-2",
        },
        {
            "perturbation_id": "p_ibu",
            "drug_name": "ibuprofen",
            "broad_pert_iname": "ibuprofen",
            "smiles_canonical": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "inchikey": "HEFNNWSXXWATRW-UHFFFAOYSA-N",
            "clinical_phase": "Launched",
            "inclusion_tier": "core_clinical",
            "qc_incompatible": False,
            "disease_area": "rheumatology",
            "moa": "cyclooxygenase inhibitor",
            "broad_id": "BRD-3",
        },
    ]
    drug_by_key = {r["drug_name"]: r for r in catalog_rows}
    exposure_sets = {
        "tahoe_ik14": set(),
        "tahoe_names": set(),
        "l1000_ci_ik14": {aspirin_ik14},  # collides on desalted InChIKey-14!
        "l1000_ci_names": set(),
        "l1000_ci_brds": set(),
        "l1000_cp_names": set(),
        "l1000_cp_brds": set(),
    }

    selected, provenance = b3.select_unseen_panel_drugs(
        seed_keys=("aspirin-sodium", "caffeine"),
        stratum="rest",
        catalog_rows=catalog_rows,
        drug_by_key=drug_by_key,
        exposure_sets=exposure_sets,
        used_panel_keys=set(),
        used_ik14s=set(),
        target_count=2,
    )
    assert [s["panel_key"] for s in selected] == ["ibuprofen", "caffeine"]
    assert provenance[0]["status"] == "substituted_collision_fallback"
    assert "l1000_compoundinfo_inchikey14" in provenance[0]["collision_sources"]
    assert provenance[0]["final_drug"] == "ibuprofen"
    assert provenance[1]["status"] == "verified_clean_seed"


# ---------------------------------------------------------------------------
# 4. Architect Adjustment #1: Cumulative Budget Cap (smoke + run <= $0.50)
# ---------------------------------------------------------------------------


def test_cumulative_budget_cap_preflight_and_midrun_guard(tmp_path: Path) -> None:
    """Enforce smoke_gross_usd + run_gross_usd <= max_budget_usd in pre-flight and mid-run."""
    # Case A: smoke=$0.05, projected run=$0.30 -> combined=$0.35 <= $0.50 -> PASS
    smoke_ok = {
        "smoke_passed": True,
        "smoke_gross_usd": 0.05,
        "cost_projection": {"projected_run_usd_with_margin": 0.30},
    }
    pf = b3.validate_preflight_cumulative_budget(smoke_ok, max_budget_usd=0.50, gpu="L40S")
    assert math.isclose(pf["remaining_budget_usd"], 0.45, rel_tol=1e-9)
    assert math.isclose(pf["effective_run_budget_usd"], 0.43, rel_tol=1e-9)
    assert pf["max_run_gpu_sec"] == int((0.43 / b3.L40S_HOURLY_USD) * 3600.0)

    # Case B: smoke=$0.12 + projected run=$0.40 = $0.52 > $0.50 -> ABORT
    smoke_over = {
        "smoke_passed": True,
        "smoke_gross_usd": 0.12,
        "cost_projection": {"projected_run_usd_with_margin": 0.40},
    }
    with pytest.raises(b3.BudgetLimitAbortError, match="cumulative budget abort"):
        b3.validate_preflight_cumulative_budget(smoke_over, max_budget_usd=0.50, gpu="L40S")

    # Case C: smoke alone consumes $0.49 leaving <= teardown reserve -> ABORT
    smoke_exhausted = {
        "smoke_passed": True,
        "smoke_gross_usd": 0.49,
        "cost_projection": {"projected_run_usd_with_margin": 0.005},
    }
    with pytest.raises(b3.BudgetLimitAbortError, match="teardown reserve"):
        b3.validate_preflight_cumulative_budget(smoke_exhausted, max_budget_usd=0.50, gpu="L40S")

    # Case D: Mid-run budget guard in execute_tasks_with_engine aborts after chunk 1 commit.
    tasks = [
        {
            "task_id": f"b3|named|d{i}|r0",
            "gate": "v2_gate_b3",
            "branch": "named",
            "panel_key": f"d{i}",
            "perturbation_id": f"p{i}",
            "drug_name": f"d{i}",
            "prompt_drug_name": f"d{i}",
            "domain_stratum": "rest",
            "exposure_group": "seen_in_tahoe",
            "modality": "small_molecule",
            "decoder_name": "tahoe",
            "repeat_idx": 0,
            "cell_idx": 0,
            "template_key": "tahoe_native_0",
            "seed": i + 1,
            "prompt_sha256": f"sha_{i}",
        }
        for i in range(4)
    ]
    ids = [[2, 10, 11] for _ in tasks]
    commits = 0

    def _commit() -> None:
        nonlocal commits
        commits += 1

    def _fake_gen(ct: Any, _ci: Any) -> list[tuple[str, int, str]]:
        time.sleep(0.02)
        return [("+TP53 -MYC", 4, "stop") for _ in ct]

    out_jsonl = tmp_path / "out.jsonl"
    skip_jsonl = tmp_path / "skip.jsonl"
    with pytest.raises(b3.BudgetLimitAbortError, match="Mid-run cumulative GPU budget guard"):
        b3.execute_tasks_with_engine(
            tasks,
            input_ids_by_task=ids,
            output_jsonl=out_jsonl,
            skipped_jsonl=skip_jsonl,
            generate_batch_fn=_fake_gen,
            checkpoint_tasks=2,
            resume=False,
            commit_fn=_commit,
            max_run_gpu_seconds=10.0,
            base_gpu_seconds=10.0,  # Already at cap after chunk 1!
        )
    assert commits == 2  # 1 initial reset commit (resume=False) + 1 chunk commit before guard
    assert len(b3.load_completed_task_keys(out_jsonl)) == 2


# ---------------------------------------------------------------------------
# 5. Architect Adjustment #2: Strict i != j Tri-Arm Metrics & Anon Consistency
# ---------------------------------------------------------------------------


def test_triarm_strict_i_neq_j_distinguishes_collapse_from_consistent_shift() -> None:
    """Verify anon_vs_anon (i != j) separates null/noise collapse from shifted consistency."""
    rng = np.random.default_rng(42)
    g = 200
    base_named = rng.normal(0.0, 1.0, size=g)
    named_reps = [base_named + rng.normal(0.0, 0.15, size=g) for _ in range(3)]

    # Scenario 1: Shifted-but-consistent anonymous response (different vector, low intra-anon noise)
    base_shifted = rng.normal(0.0, 1.0, size=g)
    anon_shifted = [base_shifted + rng.normal(0.0, 0.15, size=g) for _ in range(3)]
    tri_shift = b3.compute_symmetric_triarm_cell_comparison(
        named_reps, anon_shifted, b3._safe_delta_spearman
    )
    assert tri_shift["named_vs_named_i_neq_j"] > 0.90
    assert abs(tri_shift["named_vs_anon_i_neq_j"]) < 0.25
    assert tri_shift["anon_vs_anon_i_neq_j"] > 0.90  # Internally consistent despite shift!
    assert tri_shift["n_named_vs_anon_pairs"] == 6
    assert tri_shift["n_named_vs_named_pairs"] == 3
    assert tri_shift["n_anon_vs_anon_pairs"] == 3

    # Scenario 2: Collapsed to independent noise -> BOTH named_vs_anon AND anon_vs_anon collapse!
    anon_noise = [rng.normal(0.0, 1.0, size=g) for _ in range(3)]
    tri_noise = b3.compute_symmetric_triarm_cell_comparison(
        named_reps, anon_noise, b3._safe_delta_spearman
    )
    assert abs(tri_noise["named_vs_anon_i_neq_j"]) < 0.25
    assert abs(tri_noise["anon_vs_anon_i_neq_j"]) < 0.25

    # Scenario 3: Shared-cell contamination test (same cell i == j has large bias, i != j immune!)
    cell_bias = [rng.normal(0.0, 5.0, size=g) for _ in range(3)]
    named_biased = [base_named + cell_bias[i] for i in range(3)]
    anon_biased = [-base_named + cell_bias[i] for i in range(3)]
    tri_bias = b3.compute_symmetric_triarm_cell_comparison(
        named_biased, anon_biased, b3._safe_cosine
    )
    # Same-cell diagnostic is fooled (~+0.92), whereas strict i != j exposes the true anti-signal!
    assert tri_bias["same_cell_i_eq_j_diagnostic"] > 0.80
    assert tri_bias["named_vs_anon_i_neq_j"] < 0.10


def test_pds_triarm_invariants_exact_and_collapsed() -> None:
    """Verify exact PDS=1.0 on identical profiles and exact chance PDS=0.500 on zero collapse."""
    rng = np.random.default_rng(7)
    k, r, g = 8, 3, 120
    drug_sigs = rng.normal(0.0, 1.0, size=(k, g))
    named_t = np.stack([drug_sigs + rng.normal(0.0, 0.05, size=(k, g)) for _ in range(r)], axis=1)
    # Identical anon tensor -> PDS_cos = 1.0 across all 3 arms.
    res_id = b3.compute_strict_i_neq_j_pds_triarm(named_t, named_t, metric="cosine")
    assert math.isclose(float(np.mean(res_id["named_vs_named_per_drug"])), 1.0, abs_tol=1e-9)
    assert math.isclose(float(np.mean(res_id["named_vs_anon_per_drug"])), 1.0, abs_tol=1e-9)
    assert math.isclose(float(np.mean(res_id["anon_vs_anon_per_drug"])), 1.0, abs_tol=1e-9)

    # Collapsed zero anon tensor -> anon_vs_anon = 0.500 exact chance, named_vs_anon = 0.500 exact.
    zero_t = np.zeros_like(named_t)
    res_z = b3.compute_strict_i_neq_j_pds_triarm(named_t, zero_t, metric="cosine")
    assert math.isclose(float(np.mean(res_z["named_vs_anon_per_drug"])), 0.5, abs_tol=1e-9)
    assert math.isclose(float(np.mean(res_z["anon_vs_anon_per_drug"])), 0.5, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 6. Pre-Registered Decision Verdicts & Policy Matrix
# ---------------------------------------------------------------------------


def test_decision_verdicts_pass_partial_and_fail() -> None:
    """Verify deterministic PASS/PARTIAL/FAIL verdicts and zero_shot_OOD policy flags."""

    def _mock_cohort(
        pds_na: float,
        pds_ac_ret: float,
        des_ret: float,
        sp_ret: float,
        rbo_ret: float,
        aa_ret: float = 0.90,
    ) -> dict[str, Any]:
        return {
            "triarm_strict_i_neq_j_metrics": {
                "pds_cos_residual_delta": {
                    "named_vs_named_i_neq_j": {"mean": 0.95},
                    "named_vs_anon_i_neq_j": {"mean": pds_na},
                    "anon_vs_anon_i_neq_j": {"mean": 0.90},
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": pds_na / 0.95},
                    "above_chance_retention_named_vs_anon": {"ratio": pds_ac_ret},
                },
                "des_sign_concordance_top100": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": des_ret},
                },
                "des_sign_concordance_top150": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": des_ret},
                },
                "delta_spearman_residual_delta": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": sp_ret},
                    "consistency_anon_vs_anon_over_named_vs_named": {"ratio": aa_ret},
                },
                "delta_spearman_predicted_lfc": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": sp_ret},
                },
                "top50_rbo_09": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": rbo_ret},
                    "consistency_anon_vs_anon_over_named_vs_named": {"ratio": aa_ret},
                },
                "top50_jaccard": {
                    "retention_named_vs_anon_over_named_vs_named": {"ratio": rbo_ret},
                },
            }
        }

    # PASS
    c_pass = _mock_cohort(0.92, 0.93, 0.88, 0.86, 0.85)
    d_pass = b3.evaluate_v2_gate_b3_decision(
        overall=c_pass,
        by_domain={"intracellular_oncology": c_pass, "rest": c_pass},
        by_exposure={"seen_in_tahoe": c_pass, "unseen_in_tahoe_and_l1000": c_pass},
    )
    assert d_pass["verdict"] == "PASS_STRUCTURAL_GENUINE"
    assert d_pass["v0_2_zero_shot_ood_policy"]["allow_blind_zero_shot_medchem_claims"] is True
    assert d_pass["v0_2_zero_shot_ood_policy"]["require_name_sensitivity_warning"] is False

    # PARTIAL
    c_part = _mock_cohort(0.80, 0.67, 0.72, 0.65, 0.60)
    d_part = b3.evaluate_v2_gate_b3_decision(
        overall=c_part,
        by_domain={"intracellular_oncology": c_part, "rest": c_part},
        by_exposure={"seen_in_tahoe": c_part, "unseen_in_tahoe_and_l1000": c_part},
    )
    assert d_part["verdict"] == "PARTIAL_NAME_SENSITIVE"
    assert d_part["v0_2_zero_shot_ood_policy"]["allow_blind_zero_shot_medchem_claims"] is False
    assert d_part["v0_2_zero_shot_ood_policy"]["require_name_sensitivity_warning"] is True

    # FAIL
    c_fail = _mock_cohort(0.55, 0.11, 0.30, 0.20, 0.15, aa_ret=0.25)
    d_fail = b3.evaluate_v2_gate_b3_decision(
        overall=c_fail,
        by_domain={"intracellular_oncology": c_fail, "rest": c_fail},
        by_exposure={"seen_in_tahoe": c_fail, "unseen_in_tahoe_and_l1000": c_fail},
    )
    assert d_fail["verdict"] == "FAIL_NAME_DEPENDENT"
    assert d_fail["v0_2_zero_shot_ood_policy"]["allow_blind_zero_shot_medchem_claims"] is False
    assert d_fail["anon_internal_consistency_regime"] == "collapsed_or_noisy_anonymous_response"


# ---------------------------------------------------------------------------
# 7. Path Sanitization, Strict Finite JSON, and Bit-Exact Analysis Determinism
# ---------------------------------------------------------------------------


def test_json_hygiene_rejects_nan_and_strips_local_paths() -> None:
    """Verify NaN/Inf rejection and portable relative path serialization."""
    with pytest.raises(ValueError, match="Non-finite"):
        b3.assert_all_finite_json({"a": [1.0, float("nan")]})
    with pytest.raises(ValueError, match="Non-finite"):
        b3.assert_all_finite_json({"a": float("inf")})

    sanitized = b3._sanitize_portable_paths_recursive(
        {"manifest_path": str((REPO_ROOT / ".cache" / "v2_s0" / "b3" / "manifest.json").resolve())}
    )
    assert sanitized["manifest_path"] == ".cache/v2_s0/b3/manifest.json"
    assert "\\" not in sanitized["manifest_path"]
    assert ":" not in sanitized["manifest_path"]


def test_prior_run_budget_deduction_and_pre_restart_billing_audit() -> None:
    """Verify prior_run_gross_usd deduction on resume and pre-restart billing audit."""
    smoke_ok = {
        "smoke_passed": True,
        "smoke_gross_usd": 0.11,
        "cost_projection": {"projected_run_usd_with_margin": 0.20},
    }
    # Pass case: $0.11 smoke + $0.14 prior + $0.20 proj = $0.45 <= $0.50
    pf = b3.validate_preflight_cumulative_budget(
        smoke_ok, max_budget_usd=0.50, gpu="L40S", prior_run_gross_usd=0.14
    )
    assert math.isclose(pf["prior_run_gross_usd"], 0.14, rel_tol=1e-9)
    assert math.isclose(pf["prior_total_spent_usd"], 0.25, rel_tol=1e-9)
    assert math.isclose(pf["remaining_budget_usd"], 0.25, rel_tol=1e-9)
    assert math.isclose(pf["proj_total_usd"], 0.45, rel_tol=1e-9)

    # Abort case: $0.11 smoke + $0.22 prior + $0.20 proj = $0.53 > $0.50
    with pytest.raises(b3.BudgetLimitAbortError, match="prior_run"):
        b3.validate_preflight_cumulative_budget(
            smoke_ok, max_budget_usd=0.50, gpu="L40S", prior_run_gross_usd=0.22
        )

    # CLI flag parses --prior-run-usd cleanly
    parsed = b3.parse_cli_args(["--stage", "analyze", "--prior-run-usd", "0.1328"])
    assert math.isclose(parsed.prior_run_usd, 0.1328, rel_tol=1e-9)

    # Pre-restart pro-rated billing audit (100 resumed + 200 completed)
    run_summary_resumed = {
        "gpu_hourly_usd": 1.95,
        "max_budget_usd": 0.50,
        "smoke_gross_usd": 0.11003080059074999,
        "run_gross_usd": 0.20740936426329165,
        "combined_gpu_seconds": 586.043381269,
        "combined_gross_usd": 0.31744016485404164,
        "worker_result": {
            "completed_this_run": 200,
            "skipped_resumed": 100,
            "model_load_time_s": 107.333168489,
            "method_wall_time_s": 275.576427074,
        },
    }
    audit = b3.compute_pre_restart_billing_audit(run_summary_resumed)
    assert audit["worker_completed_this_run"] == 200
    assert audit["worker_skipped_resumed"] == 100
    assert audit["pre_restart_resumed_tasks"] == 100
    assert audit["pre_restart_estimation_method"] == (
        "prorated_single_container_load_plus_per_task_wall_time"
    )
    assert math.isclose(audit["pre_restart_estimated_gross_usd"], 0.13277408193, rel_tol=1e-6)
    assert math.isclose(audit["estimated_total_billed_gross_usd"], 0.45021424678, rel_tol=1e-6)
    assert audit["estimated_total_within_budget"] is True

    # Uninterrupted run (0 resumed) -> pre-restart spend == 0.0
    run_summary_clean = {
        "gpu_hourly_usd": 1.95,
        "max_budget_usd": 0.50,
        "smoke_gross_usd": 0.10,
        "run_gross_usd": 0.25,
        "combined_gpu_seconds": 646.0,
        "combined_gross_usd": 0.35,
        "worker_result": {"completed_this_run": 300, "skipped_resumed": 0},
    }
    audit_clean = b3.compute_pre_restart_billing_audit(run_summary_clean)
    assert audit_clean["pre_restart_estimated_gross_usd"] == 0.0
    assert math.isclose(audit_clean["estimated_total_billed_gross_usd"], 0.35, rel_tol=1e-9)
    assert audit_clean["estimated_total_within_budget"] is True
