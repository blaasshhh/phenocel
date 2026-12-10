"""Offline Zero-GPU / Zero-Modal / Zero-Network unit tests for ``scripts/run_v2_gates_gpu.py``."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

UNIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNIT_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UNIT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_v2_gates_gpu as v2gpu  # noqa: E402

from phenocel.index.alignment import ControlsDataset, build_gene_alignment_map  # noqa: E402
from phenocel.inference.prompt_builder import (  # noqa: E402
    PromptBuilder,
    compute_mean_shift_baseline,
    compute_prompt_sha256,
    format_top_genes,
    wrap_gemma4_turn,
)
from phenocel.schemas import RESEARCH_USE_ONLY_NOTICE, PerturbationSpec  # noqa: E402

HAS_H5PY: bool = importlib.util.find_spec("h5py") is not None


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


def test_run_v2_gates_gpu_ast_modal170_zero_heavy_imports_and_lf() -> None:
    """Enforce Modal 1.7.0, Zero-heavy-top-level-import, no abs-expr Pearson, and LF invariants."""
    script_path = SCRIPTS_DIR / "run_v2_gates_gpu.py"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF line endings found in scripts/run_v2_gates_gpu.py"
    assert b"\r\n" not in Path(__file__).read_bytes(), (
        "CRLF line endings found in tests/unit/test_v2_gates_gpu.py"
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
                "import run_v2_gates_gpu; "
                "bad = [m for m in ('torch','transformers','vllm','h5py','rdkit',"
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
# 2. RPE1 Control Preprocessing (Synthetic HDF5 Fixtures)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_H5PY, reason="h5py required for synthetic HDF5 RPE1 control tests")
def test_rpe1_control_preprocessing_validates_remap_isoform_sum_and_umi(tmp_path: Path) -> None:
    """Verify raw non-negativity, ENSG remap, HSPA14 isoform sum, MALAT1 excl, UMI & ordinal."""
    import h5py

    # Build a 40-gene synthetic rpe1/k562 protein-coding vocab + 42-gene tahoe vocab.
    markers = ["VIM", "FN1", "EGFR", "HBG2", "HBA1", "MYC", "KRT7", "BCR", "ABL1"]
    remapped_target = ["YARS1", "HSPA14"]
    extras = [f"GENE{i:03d}" for i in range(29)]
    rpe1_genes = markers + remapped_target + extras  # 40 genes
    tahoe_genes = rpe1_genes + ["TONLY1", "TONLY2"]  # 42 genes

    # Raw HDF5 var columns:
    # - direct matches (exclude HBG2, HBA1 so they stay 0.0 in RPE1!)
    # - ENSG remap: "YARS" (ENSG00000134684) -> "YARS1"
    # - duplicate isoform: two columns for "HSPA14" (ENSG00000187522 + alias "HSPA14_ALT")
    # - excluded non-protein-coding: "MALAT1"
    var_names = (
        ["VIM", "FN1", "EGFR", "MYC", "KRT7", "BCR", "ABL1"]
        + ["YARS", "HSPA14", "HSPA14_ALT", "MALAT1"]
        + extras
    )
    var_ids = (
        [f"ENSG000000000{i:02d}" for i in range(7)]
        + ["ENSG00000134684", "ENSG00000187522", "ENSG00000187522", "ENSG00000251562"]
        + [f"ENSG000001000{i:02d}" for i in range(len(extras))]
    )

    rng = np.random.default_rng(202612)
    n_var = len(var_names)
    # 5 obs: 4 core_control + 1 perturbed; select top-3 by num_cells_filtered.
    base_profile = rng.uniform(5.0, 200.0, size=n_var)
    base_profile[0] = 5000.0  # VIM very high
    base_profile[1] = 2000.0  # FN1 high
    base_profile[2] = 300.0  # EGFR expressed
    base_profile[8] = 40.0  # HSPA14 isoform 1
    base_profile[9] = 60.0  # HSPA14 isoform 2 -> sum = 100.0 before UMI scaling
    base_profile[10] = 9999.0  # MALAT1 huge count -> MUST be excluded!

    x_raw = np.stack(
        [
            base_profile * 1.01,
            base_profile * 0.99,
            base_profile * 1.03,
            base_profile * 0.97,
            base_profile * 0.95,
        ],
        axis=0,
    ).astype(np.float64)
    obs_labels = [
        "100_non-targeting_nt_nt",
        "101_non-targeting_nt_nt",
        "102_non-targeting_nt_nt",
        "103_non-targeting_nt_nt",
        "200_MYC_P1P2_ENSG00000136997",
    ]
    core_ctrl = np.array([True, True, True, True, False], dtype=np.bool_)
    num_cells = np.array([250.0, 120.0, 300.0, 200.0, float("nan")], dtype=np.float64)

    raw_h5 = tmp_path / "rpe1_raw_bulk_01.h5ad"
    norm_h5 = tmp_path / "rpe1_normalized_bulk_01.h5ad"
    str_dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(raw_h5, "w") as fh:
        fh.create_dataset("X", data=x_raw)
        obs = fh.create_group("obs")
        obs.create_dataset("gene_transcript", data=np.array(obs_labels, dtype=object), dtype=str_dt)
        obs.create_dataset("core_control", data=core_ctrl)
        obs.create_dataset("num_cells_filtered", data=num_cells)
        var = fh.create_group("var")
        var.create_dataset("gene_name", data=np.array(var_names, dtype=object), dtype=str_dt)
        var.create_dataset("gene_id", data=np.array(var_ids, dtype=object), dtype=str_dt)

    with h5py.File(norm_h5, "w") as fh:
        var = fh.create_group("var")
        var.create_dataset("gene_id", data=np.array(var_ids, dtype=object), dtype=str_dt)
        var.create_dataset("clean_mean", data=np.mean(x_raw, axis=0))

    gm_path = tmp_path / "gene_metadata.parquet"
    pq.write_table(
        pa.table(
            {
                "gene_symbol": ["YARS1", "HSPA14"],
                "ensembl_id": ["ENSG00000134684", "ENSG00000187522"],
            }
        ),
        gm_path,
    )

    t_mat = np.log1p(
        rng.uniform(0.1, 10.0, size=(3, len(tahoe_genes)))
        * (v2gpu.TAHOE_TARGET_UMI / 200.0)
    ).astype(np.float32)
    k_mat = np.log1p(
        rng.uniform(0.1, 10.0, size=(3, len(rpe1_genes)))
        * (v2gpu.K562_NATIVE_UMI / 200.0)
    ).astype(np.float32)
    tahoe_ds = ControlsDataset(
        dataset_name="tahoe",
        genes=tuple(tahoe_genes),
        cell_ids=("t0", "t1", "t2"),
        expression_matrix=t_mat,
        umi_sums=np.expm1(t_mat.astype(np.float64)).sum(axis=1),
    )
    k562_ds = ControlsDataset(
        dataset_name="k562",
        genes=tuple(rpe1_genes),
        cell_ids=("k0", "k1", "k2"),
        expression_matrix=k_mat,
        umi_sums=np.expm1(k_mat.astype(np.float64)).sum(axis=1),
    )

    res = v2gpu.build_rpe1_control_profiles(
        rpe1_raw_h5ad_path=raw_h5,
        rpe1_norm_h5ad_path=norm_h5,
        gene_metadata_parquet_path=gm_path,
        rpe1_genes=rpe1_genes,
        rpe1_mean_delta_global={g: 0.01 for g in rpe1_genes},
        tahoe_controls=tahoe_ds,
        k562_controls=k562_ds,
        tahoe_mean_delta_global={g: 0.01 for g in tahoe_genes},
        work_dir=tmp_path / "work",
        n_controls=3,
    )
    audit = res["audit"]
    assert audit["core_control_all_finite_nonnegative"] is True
    assert audit["selected_num_cells_filtered"] == [300, 250, 200]
    assert audit["duplicate_isoform_symbols_summed"] == ["HSPA14"]
    assert "MALAT1" in audit["excluded_examples"]
    assert audit["n_ensg_remapped_cols"] == 2  # YARS -> YARS1 + HSPA14_ALT -> HSPA14
    assert audit["renorm_ordinal_invariance_passed"] == 3
    for u in audit["native_actual_umi_sums"]:
        assert abs(u - v2gpu.RPE1_TARGET_UMI) < 0.05
    for u in audit["renorm_actual_umi_sums"]:
        assert abs(u - v2gpu.TAHOE_TARGET_UMI) < 0.05
    # Verify HSPA14 isoform counts were genuinely summed (ratio vs EGFR=300 is 100/300 = 1/3).
    hspa14_idx = rpe1_genes.index("HSPA14")
    egfr_idx = rpe1_genes.index("EGFR")
    hspa14_umi = float(np.expm1(float(res["ctrl_matrix"][0, hspa14_idx])))
    egfr_umi = float(np.expm1(float(res["ctrl_matrix"][0, egfr_idx])))
    assert math.isclose(hspa14_umi / egfr_umi, 100.0 / 300.0, rel_tol=1e-4)

    # Verify negative raw counts (e.g. mistakenly passing z-scored matrix) are strictly rejected.
    bad_h5 = tmp_path / "rpe1_bad_neg.h5ad"
    x_neg = x_raw.copy()
    x_neg[0, 0] = -1.25
    with h5py.File(bad_h5, "w") as fh:
        fh.create_dataset("X", data=x_neg)
        obs = fh.create_group("obs")
        obs.create_dataset("gene_transcript", data=np.array(obs_labels, dtype=object), dtype=str_dt)
        obs.create_dataset("core_control", data=core_ctrl)
        obs.create_dataset("num_cells_filtered", data=num_cells)
        var = fh.create_group("var")
        var.create_dataset("gene_name", data=np.array(var_names, dtype=object), dtype=str_dt)
        var.create_dataset("gene_id", data=np.array(var_ids, dtype=object), dtype=str_dt)

    with pytest.raises(ValueError, match="negative values"):
        v2gpu.build_rpe1_control_profiles(
            rpe1_raw_h5ad_path=bad_h5,
            rpe1_norm_h5ad_path=norm_h5,
            gene_metadata_parquet_path=gm_path,
            rpe1_genes=rpe1_genes,
            rpe1_mean_delta_global={g: 0.01 for g in rpe1_genes},
            tahoe_controls=tahoe_ds,
            k562_controls=k562_ds,
            tahoe_mean_delta_global={g: 0.01 for g in tahoe_genes},
            work_dir=tmp_path / "work_bad",
            n_controls=3,
        )


# ---------------------------------------------------------------------------
# 3. Combinatorial Prompt Serialization (A+B vs B+A) & Concentration Format
# ---------------------------------------------------------------------------


def test_combinatorial_prompts_and_concentration_format_sha256_parity() -> None:
    """Verify 1:1 SHA-256 parity with PromptBuilder for dual-CRISPRi, dual-drug, & '5.0 uM'."""
    assert v2gpu.format_concentration_um_pure(0.05) == "0.05 uM"
    assert v2gpu.format_concentration_um_pure(0.5) == "0.5 uM"
    assert v2gpu.format_concentration_um_pure(5.0) == "5 uM"

    genes = tuple(f"G{i:03d}" for i in range(25))
    ctrl = np.linspace(0.5, 4.0, len(genes), dtype=np.float32)
    base = compute_mean_shift_baseline(ctrl, genes, {g: 0.02 for g in genes})
    kg = {
        "PSMB5": "PSMB5\nPSMB5 encodes the 20S proteasome catalytic subunit beta-5.",
        "MTOR": "MTOR\nMTOR encodes mechanistic target of rapamycin kinase.",
    }
    templates = {
        "preamble": v2gpu.PREAMBLE,
        "kg_sentences": kg,
        "cell_templates": {
            "k562_crispr_0": {
                "source_genes": format_top_genes(ctrl, genes, k=1000),
                "baseline_genes": format_top_genes(base, genes, k=1000),
            },
            "tahoe_native_0": {
                "source_genes": format_top_genes(ctrl, genes, k=1000),
                "baseline_genes": format_top_genes(base, genes, k=1000),
            },
        },
    }
    pb = PromptBuilder(kg_sentences=kg)

    # Dual-CRISPRi A+B vs B+A
    spec_ab = PerturbationSpec(
        modality="combinatorial",
        context_id="k562_aligned",
        decoder_name="k562",
        components=[
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="k562",
                gene_symbol="PSMB5",
            ),
            PerturbationSpec(
                modality="crispr_knockdown",
                context_id="k562_aligned",
                decoder_name="k562",
                gene_symbol="MTOR",
            ),
        ],
    )
    spec_ba = PerturbationSpec(
        modality="combinatorial",
        context_id="k562_aligned",
        decoder_name="k562",
        components=[spec_ab.components[1], spec_ab.components[0]],
    )
    prompt_ab, sha_ab = pb.build_with_hash(spec_ab, genes, ctrl, base)
    prompt_ba, sha_ba = pb.build_with_hash(spec_ba, genes, ctrl, base)
    assert sha_ab != sha_ba

    task_ab = {
        "task_id": "b2a|PSMB5__MTOR|r0",
        "modality": "combinatorial",
        "template_key": "k562_crispr_0",
        "components": [
            {"modality": "crispr_knockdown", "gene_symbol": "PSMB5"},
            {"modality": "crispr_knockdown", "gene_symbol": "MTOR"},
        ],
        "prompt_sha256": sha_ab,
    }
    task_ba = {
        "task_id": "b2a|MTOR__PSMB5|r0",
        "modality": "combinatorial",
        "template_key": "k562_crispr_0",
        "components": [
            {"modality": "crispr_knockdown", "gene_symbol": "MTOR"},
            {"modality": "crispr_knockdown", "gene_symbol": "PSMB5"},
        ],
        "prompt_sha256": sha_ba,
    }
    assert v2gpu.reconstruct_turn_prompt(task_ab, templates, verify_sha256=True) == prompt_ab
    assert v2gpu.reconstruct_turn_prompt(task_ba, templates, verify_sha256=True) == prompt_ba
    assert prompt_ab.index("Gene knockdown: PSMB5") < prompt_ab.index("Gene knockdown: MTOR")
    assert prompt_ba.index("Gene knockdown: MTOR") < prompt_ba.index("Gene knockdown: PSMB5")

    # Dual-drug A+B vs B+A
    d_a = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="dabrafenib",
        smiles="CC(C)(C)c1nc(-c2cccc(NS(=O)(=O)c3c(F)cccc3F)c2F)c(-c2ccnc(N)n2)s1",
        concentration_um=0.5,
    )
    d_b = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="trametinib",
        smiles="CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
        concentration_um=0.5,
    )
    combo_d_ab = PerturbationSpec(
        modality="combinatorial",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        components=[d_a, d_b],
    )
    combo_d_ba = PerturbationSpec(
        modality="combinatorial",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        components=[d_b, d_a],
    )
    p_dab, sha_dab = pb.build_with_hash(combo_d_ab, genes, ctrl, base)
    p_dba, sha_dba = pb.build_with_hash(combo_d_ba, genes, ctrl, base)
    assert sha_dab != sha_dba

    t_dab = {
        "task_id": "b2b|dab__tram|r0",
        "modality": "combinatorial",
        "template_key": "tahoe_native_0",
        "components": [
            {
                "modality": "small_molecule",
                "drug_name": d_a.drug_name,
                "smiles": d_a.smiles,
                "concentration_um": 0.5,
            },
            {
                "modality": "small_molecule",
                "drug_name": d_b.drug_name,
                "smiles": d_b.smiles,
                "concentration_um": 0.5,
            },
        ],
        "prompt_sha256": sha_dab,
    }
    assert v2gpu.reconstruct_turn_prompt(t_dab, templates, verify_sha256=True) == p_dab

    # Format control "5 uM" vs "5.0 uM" override
    d_5 = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="belinostat",
        smiles="O=C(/C=C/c1cccc(S(=O)(=O)Nc2ccccc2)c1)NO",
        concentration_um=5.0,
    )
    p_5, sha_5 = pb.build_with_hash(d_5, genes, ctrl, base)
    assert "\nConcentration: 5 uM\n" in p_5

    body_50 = (
        f"{v2gpu.PREAMBLE}\n\n"
        f"Drug name: {d_5.drug_name}\n"
        f"Drug SMILES: {d_5.smiles}\n"
        "Concentration: 5.0 uM\n\n"
        f"Source: {templates['cell_templates']['tahoe_native_0']['source_genes']}\n\n"
        f"Mean Global prediction: "
        f"{templates['cell_templates']['tahoe_native_0']['baseline_genes']}\n"
        "Target: "
    )
    p_50 = wrap_gemma4_turn(body_50)
    sha_50 = compute_prompt_sha256(p_50)
    assert sha_50 != sha_5
    t_50 = {
        "task_id": "c_fmt|belinostat|r0",
        "modality": "small_molecule",
        "template_key": "tahoe_native_0",
        "drug_name": d_5.drug_name,
        "smiles": d_5.smiles,
        "concentration_um": 5.0,
        "concentration_str_override": "5.0 uM",
        "prompt_sha256": sha_50,
    }
    assert v2gpu.reconstruct_turn_prompt(t_50, templates, verify_sha256=True) == p_50


# ---------------------------------------------------------------------------
# 4. Statistical Math Helpers (PDS, DES, RBO, i!=j, OLS, Monotonicity, 3x3, Szalai)
# ---------------------------------------------------------------------------


def test_pds_des_and_rbo_invariants() -> None:
    """Verify PDS=1.0 identity / 0.500 collapsed, DES concordance, and RBO_0.9 properties."""
    rng = np.random.default_rng(101)
    ref = rng.normal(0.0, 1.0, size=(20, 60))

    # Identity -> PDS=1.0, AUROC=1.0, top1=1.0, top5=1.0
    for metric in ("cosine", "l1"):
        res_id = v2gpu.compute_pds_matrix(ref, ref, metric=metric)
        assert math.isclose(res_id["mean_pds"], 1.0, abs_tol=1e-12)
        assert math.isclose(res_id["pairwise_auroc"], 1.0, abs_tol=1e-12)
        assert math.isclose(res_id["top1_accuracy"], 1.0, abs_tol=1e-12)
        assert math.isclose(res_id["top5_accuracy"], 1.0, abs_tol=1e-12)

        # Collapsed zero model -> PDS=0.500 exact, AUROC=0.500 exact!
        res_zero = v2gpu.compute_pds_matrix(np.zeros_like(ref), ref, metric=metric)
        assert math.isclose(res_zero["mean_pds"], 0.5, abs_tol=1e-12)
        assert math.isclose(res_zero["pairwise_auroc"], 0.5, abs_tol=1e-12)

    # DES checks
    v_ref = np.linspace(-5.0, 5.0, 200)
    des_same = v2gpu.compute_des_vs_reference(v_ref, v_ref, top_k_list=(50, 100))
    assert math.isclose(des_same["sign_concordance_top50"], 1.0, abs_tol=1e-12)
    assert math.isclose(des_same["signed_top100_deg_jaccard"], 1.0, abs_tol=1e-12)
    des_flip = v2gpu.compute_des_vs_reference(-v_ref, v_ref, top_k_list=(50, 100))
    assert math.isclose(des_flip["sign_concordance_top50"], 0.0, abs_tol=1e-12)
    assert math.isclose(des_flip["signed_top100_deg_jaccard"], 0.0, abs_tol=1e-12)
    des_zero = v2gpu.compute_des_vs_reference(np.zeros_like(v_ref), v_ref, top_k_list=(50,))
    assert math.isclose(des_zero["sign_concordance_top50"], 0.0, abs_tol=1e-12)
    assert math.isclose(des_zero["pred_nonzero_coverage_top50"], 0.0, abs_tol=1e-12)

    # RBO_0.9 checks
    toks = [f"+G{i:03d}" for i in range(50)]
    rn, rr = v2gpu.rank_biased_overlap_both(toks, toks, p=0.9, depth=50)
    assert math.isclose(rn, 1.0, abs_tol=1e-12)
    assert math.isclose(rr, 1.0 - 0.9**50, abs_tol=1e-9)
    neg_toks = [f"-G{i:03d}" for i in range(50)]
    assert v2gpu.rank_biased_overlap(toks, neg_toks, p=0.9, depth=50) == 0.0
    # Top-weightedness: replacing rank 1 hurts far more than replacing rank 50.
    swap_top = ["+OTHER"] + toks[1:]
    swap_bot = toks[:-1] + ["+OTHER"]
    assert v2gpu.rank_biased_overlap(toks, swap_top) < v2gpu.rank_biased_overlap(toks, swap_bot)


def test_symmetric_cross_cell_i_neq_j_excludes_same_cell_confound() -> None:
    """Adjustment #1: ``same_cell (i == j)`` MUST be excluded from primary ``i != j`` distance."""
    # Construct 3 orthonormal cell vectors: conditions A and B are IDENTICAL on each cell c_i!
    # So same_cell distance (i == j) = 0.0, while true cross-cell distance (i != j) = 1.0,
    # matching intra-condition noise floor (i < j) = 1.0 -> exact 1.00 ratio (zero false shift!).
    cells = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    comp = v2gpu.compute_symmetric_cross_cell_comparison(
        cells, cells, v2gpu._safe_cosine_distance
    )
    assert comp["n_cross_pairs"] == 6
    assert comp["n_intra_pairs"] == 3
    assert comp["n_same_cell_pairs"] == 3
    assert math.isclose(float(comp["same_cell_i_eq_j_diagnostic"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(comp["cross_i_neq_j_mean"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(comp["intra_a_i_lt_j_mean"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(comp["intra_b_i_lt_j_mean"]), 1.0, abs_tol=1e-12)


def test_orthogonal_ols_anti_subadditivity_and_nonadditive_residual() -> None:
    """Verify res_ols==0 on AB=0.5*(A+B) (while res_add!=0) and rho(res_ols)>0 on residual."""
    rng = np.random.default_rng(2026)
    g = 300
    a = rng.normal(0.0, 1.0, size=g)
    b = rng.normal(0.0, 1.0, size=g)

    # 1. Pure subadditive average AB = 0.5*(A + B): res_ols MUST be identically zero!
    ab_sub = 0.5 * (a + b)
    fit_sub = v2gpu.compute_linear_and_ols_residuals(a, b, ab_sub)
    assert math.isclose(fit_sub["alpha"], 0.5, abs_tol=1e-10)
    assert math.isclose(fit_sub["beta"], 0.5, abs_tol=1e-10)
    assert float(np.linalg.norm(fit_sub["res_ols"])) < 1e-12
    assert float(np.linalg.norm(fit_sub["res_add"])) > 5.0
    assert math.isclose(fit_sub["r2_ols_uncentered"], 1.0, abs_tol=1e-12)

    # 2. Genuine reproducible orthogonal non-additive residual across 3 independent cells (i != j).
    e_raw = rng.normal(0.0, 0.8, size=g)
    # Orthogonalize e_true against span(a, b)
    q_basis, _ = np.linalg.qr(np.column_stack([a, b]))
    e_true = e_raw - q_basis @ (q_basis.T @ e_raw)
    res_ols_reps = []
    for _r in range(3):
        a_r = a + rng.normal(0.0, 0.05, size=g)
        b_r = b + rng.normal(0.0, 0.05, size=g)
        ab_r = 0.6 * a_r + 0.4 * b_r + e_true + rng.normal(0.0, 0.1, size=g)
        fit_r = v2gpu.compute_linear_and_ols_residuals(a_r, b_r, ab_r)
        res_ols_reps.append(fit_r["res_ols"])
    rhos = [
        v2gpu._safe_spearman(res_ols_reps[i], res_ols_reps[j])
        for i in range(3)
        for j in range(i + 1, 3)
    ]
    assert all(r > 0.75 for r in rhos), (
        f"Expected reproducible non-additive residual rho > 0.75, got {rhos}"
    )


def test_dual_component_retention_balanced_vs_collapsed() -> None:
    """Verify balanced AB retains both A/B DEGs while collapsed AB=A flags full dominance."""
    g = 120
    vocab = [f"G{i:03d}" for i in range(g)]
    res_a = np.zeros(g, dtype=np.float64)
    res_b = np.zeros(g, dtype=np.float64)
    res_a[:50] = np.linspace(1.0, 0.5, 50)
    res_b[50:100] = np.linspace(-1.0, -0.5, 50)

    # Balanced composition
    res_ab_bal = 0.5 * (res_a + res_b)
    w_bal = {vocab[i]: float(res_ab_bal[i]) for i in range(100)}
    ret_bal = v2gpu.compute_dual_component_retention(
        res_a, res_b, res_ab_bal, w_bal, vocab, top_k=50
    )
    assert math.isclose(float(ret_bal["min_retention_sign_match"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(ret_bal["dominance_ratio_sign_match"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(ret_bal["min_retention_stage1_support"]), 1.0, abs_tol=1e-12)

    # Single-component collapse (AB == A)
    w_col = {vocab[i]: float(res_a[i]) for i in range(50)}
    ret_col = v2gpu.compute_dual_component_retention(res_a, res_b, res_a, w_col, vocab, top_k=50)
    assert math.isclose(float(ret_col["retention_a_sign_match"]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(ret_col["retention_b_sign_match"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(ret_col["min_retention_sign_match"]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(ret_col["dominance_ratio_sign_match"]), 1.0, abs_tol=1e-9)


def test_dose_monotonicity_wilcoxon_and_dual_scale_3x3_matrix() -> None:
    """Verify dose monotonicity Wilcoxon + Adjustment #3 dual-scale 3x3 dose matrix."""
    v005 = np.linspace(1.0, 2.0, 12)
    v05 = v005 * 1.5
    v5 = v005 * 2.5
    mono = v2gpu.compute_dose_monotonicity_summary(v005, v05, v5)
    assert math.isclose(mono["strict_005_lt_05_lt_5_rate"], 1.0, abs_tol=1e-12)
    assert math.isclose(mono["gt_5_over_005_rate"], 1.0, abs_tol=1e-12)
    assert math.isclose(mono["median_fold_5_over_005"], 2.5, rel_tol=1e-6)
    assert mono["wilcoxon_005_less_5"]["pvalue"] < 0.001

    # Flat constant vectors: zero-diff safe, p=1.0, zero NaN.
    flat = v2gpu.compute_dose_monotonicity_summary(v005, v005, v005)
    assert math.isclose(flat["wilcoxon_005_less_5"]["pvalue"], 1.0, abs_tol=1e-12)
    assert flat["gt_5_over_005_rate"] == 0.0

    # Adjustment #3: synthetic 3x3 dose-specific drug matrix (12 panel drugs out of 24 total).
    rng = np.random.default_rng(777)
    n_all, n_panel, g = 24, 12, 80
    doses = (0.05, 0.5, 5.0)
    # Distinct dose-specific patterns plus realistic gene-level basal scale heterogeneity.
    gene_scale = rng.uniform(0.2, 5.0, size=(1, g))
    base_drug = rng.normal(0.0, 0.3, size=(n_all, g))
    dose_specific = {d: rng.normal(0.0, 1.0, size=(n_all, g)) for d in doses}
    amp_scale = {0.05: 0.5, 0.5: 1.0, 5.0: 2.5}

    real_all = {
        d: (amp_scale[d] * (base_drug + dose_specific[d])) * gene_scale for d in doses
    }
    pred_panel = {
        d: amp_scale[d] * (base_drug[:n_panel] + dose_specific[d][:n_panel])
        + rng.normal(0.0, 0.1, size=(n_panel, g))
        for d in doses
    }
    panel_rows = {d: list(range(n_panel)) for d in doses}

    res_3x3 = v2gpu.compute_dual_scale_dose_matrix(
        pred_panel, real_all, panel_rows, doses=doses
    )
    for mode in (
        "per_dose_col_then_row_zscore",
        "pooled_across_doses_col_then_row_zscore",
        "pooled_across_doses_col_zscore_unscaled_rows",
    ):
        mat = res_3x3[mode]["matrix"]
        # Every diagonal cell strictly beats off-diagonal cells on cosine & PDS!
        assert mat["5.0_uM"]["5.0_uM"]["mean_per_drug_cosine"] > mat["0.05_uM"]["5.0_uM"][
            "mean_per_drug_cosine"
        ]
        assert mat["0.05_uM"]["0.05_uM"]["mean_per_drug_cosine"] > mat["5.0_uM"]["0.05_uM"][
            "mean_per_drug_cosine"
        ]
        assert mat["5.0_uM"]["5.0_uM"]["pds_cosine"] > 0.95
        tests = res_3x3[mode]["paired_dose_specificity_tests"]
        assert tests["pred_high_gt_pred_low_on_real_high_cosine"]["pvalue"] < 0.01
        assert tests["pred_low_gt_pred_high_on_real_low_cosine"]["pvalue"] < 0.01


def test_decoupled_szalai_scoring_matches_exact_formula() -> None:
    """Verify decoupled Szalai scoring against frozen anchors (combined, acute, prolif)."""
    anchors = {
        "szalai_combined": {"ref_median": 0.01, "ref_scale": 0.05},
        "acute_stress_z": {"ref_median": 0.02, "ref_scale": 0.04},
        "prolif_arrest_z": {"ref_median": 0.00, "ref_scale": 0.05},
    }
    # Pure acute stress upregulation (all 6 SZALAI_STRESS_UP = +1.0, prolif = 0.0).
    w_stress = {g: 1.0 for g in v2gpu.SZALAI_STRESS_UP}
    sc = v2gpu.score_stage1_w_bar_decoupled_szalai(w_stress, anchors)
    # acute raw_cos = 6 / (sqrt(6) * sqrt(6)) = 1.0 -> z = (1.0 - 0.02) / 0.04 = 24.5
    assert math.isclose(sc["acute_stress_z"]["raw_cosine"], 1.0, abs_tol=1e-9)
    assert math.isclose(sc["acute_stress_z"]["z"], 24.5, rel_tol=1e-6)
    # prolif raw_cos = 0.0 -> z = 0.0
    assert math.isclose(sc["prolif_arrest_z"]["raw_cosine"], 0.0, abs_tol=1e-9)
    assert math.isclose(sc["prolif_arrest_z"]["z"], 0.0, abs_tol=1e-9)
    # combined raw_cos = 6 / (sqrt(6) * sqrt(10)) = sqrt(0.6)
    exp_comb = math.sqrt(0.6)
    assert math.isclose(sc["szalai_combined"]["raw_cosine"], exp_comb, abs_tol=1e-9)
    assert math.isclose(sc["szalai_combined"]["z"], (exp_comb - 0.01) / 0.05, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Pre-Flight Budget Guard & JSON / Artifact Hygiene
# ---------------------------------------------------------------------------


def test_preflight_budget_guard_aborts_when_projected_exceeds_cap() -> None:
    """Verify pre-flight guard rejects failed smoke and projected spend > max_budget_usd."""
    smoke_ok = {
        "smoke_passed": True,
        "smoke_gross_usd": 0.11,
        "cost_projection": {"projected_run_usd_with_1_35x_margin": 1.85},
    }
    pf = v2gpu.validate_preflight_smoke_and_budget(smoke_ok, max_budget_usd=2.50, gpu="L40S")
    assert pf["proj_total_usd"] < 2.50
    assert pf["max_run_gpu_sec"] > 60

    with pytest.raises(v2gpu.BudgetLimitAbortError, match="Pre-flight budget abort"):
        v2gpu.validate_preflight_smoke_and_budget(smoke_ok, max_budget_usd=1.50, gpu="L40S")

    smoke_fail = {"smoke_passed": False, "gate_failures": ["leakage"]}
    with pytest.raises(RuntimeError, match="smoke_passed is False"):
        v2gpu.validate_preflight_smoke_and_budget(smoke_fail, max_budget_usd=2.50, gpu="L40S")


def test_json_hygiene_portable_paths_and_benchmark_artifact_audit(tmp_path: Path) -> None:
    """Verify NaN/Inf rejection, portable path sanitization, and live artifact hygiene."""
    with pytest.raises(ValueError, match="Non-finite float"):
        v2gpu.assert_all_finite_json({"ok": 1.0, "bad": float("nan")})
    with pytest.raises(ValueError, match="Non-finite float"):
        v2gpu.assert_all_finite_json({"ok": [float("inf")]})

    out_p = tmp_path / "strict.json"
    v2gpu.write_json_strict(out_p, {"b": 2, "a": 1.5})
    raw = out_p.read_bytes()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8").startswith('{\n  "a": 1.5,\n  "b": 2\n}')

    cleaned = v2gpu._sanitize_portable_paths_recursive(
        {
            "rpe1_raw_bulk_path": str(Path.cwd() / ".cache" / "v2_gates" / "rpe1.h5ad"),
            "nested": [{"rpe1_controls_npz_path": ".cache\\v2_gates_gpu\\rpe1_controls.npz"}],
        }
    )
    assert cleaned["rpe1_raw_bulk_path"] == ".cache/v2_gates/rpe1.h5ad"
    assert cleaned["nested"][0]["rpe1_controls_npz_path"] == ".cache/v2_gates_gpu/rpe1_controls.npz"

    # Also verify real benchmarks/v2_gates_b_c.json if already generated.
    artifact = REPO_ROOT / "benchmarks" / "v2_gates_b_c.json"
    if artifact.is_file():
        raw_text = artifact.read_text(encoding="utf-8")
        assert b"\r\n" not in artifact.read_bytes()

        def _reject_constant(token: str) -> Any:
            raise ValueError(f"Non-finite JSON constant detected: {token!r}")

        parsed = json.loads(raw_text, parse_constant=_reject_constant)
        bad_path_tokens = ["C:\\", "C:/", "Users/", "Users\\", "/home/", "/Users/"]
        home_name = Path.home().name
        if home_name and len(home_name) >= 3:
            bad_path_tokens.append(home_name)
        for bad_path_tok in bad_path_tokens:
            assert bad_path_tok not in raw_text, f"Local user path leaked: {bad_path_tok!r}"
        assert parsed["provenance"]["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE
        assert parsed["gate_b1_non_tumor_rpe1_vs_k562"]["domain_status"] == "in_distribution"
        assert (
            parsed["reconstruction_audit"]["b1_rpe1_drug_stage1_only_stage2_decoded"] is False
        )
        for b2_key in ("gate_b2a_verdict", "gate_b2b_verdict"):
            b2_v = parsed["decisions"][b2_key]
            assert b2_v["classification"] != "reproducible_epistasis"
            assert b2_v["wet_lab_combinatorial_ground_truth_benchmarked"] is False
            assert "pillar3_reproducible_epistasis" not in b2_v["criteria"]
            assert "pillar3_reproducible_nonadditive_model_residual" in b2_v["criteria"]
        all_keys = _collect_all_json_keys(parsed)
        for k in all_keys:
            kl = k.lower()
            assert "absolute_expression_pearson" not in kl
            assert "abs_expr_pearson" not in kl

    # Smoke-check alignment helper remains imported cleanly without torch.
    aln = build_gene_alignment_map(["A", "B", "C"], ["B", "C", "D"])
    assert aln.shared_genes == ("B", "C")


# ---------------------------------------------------------------------------
# 6. Circuit Breaker, Decision Branching & Strict Assay Decoder Isolation
# ---------------------------------------------------------------------------


def test_evaluate_circuit_breaker_thresholds_and_late_tail_tolerance() -> None:
    """Verify double circuit breaker triggers on error/head500/full rates and spares late tails."""
    # Below min_tasks: never triggers even with high error rate.
    below = v2gpu.evaluate_circuit_breaker(
        n_processed=10,
        n_errors=5,
        n_syntax_valid_tokens=50,
        n_total_tokens=100,
        min_tasks=20,
    )
    assert below["triggered"] is False

    # Clean pass with late-tail loops kept under 8% full malformed and <= 1% head500 malformed.
    clean = v2gpu.evaluate_circuit_breaker(
        n_processed=100,
        n_errors=1,
        n_syntax_valid_tokens=9400,
        n_total_tokens=10000,
        n_head_valid_tokens=4960,
        n_head_total_tokens=5000,
        n_late_tail_loop_seqs=4,
        min_tasks=20,
    )
    assert clean["triggered"] is False
    assert clean["n_late_tail_loop_seqs"] == 4

    # Error rate > 1% triggers.
    err_trip = v2gpu.evaluate_circuit_breaker(
        n_processed=100,
        n_errors=2,
        n_syntax_valid_tokens=10000,
        n_total_tokens=10000,
        min_tasks=20,
    )
    assert err_trip["triggered"] is True
    assert any("error_rate" in r for r in err_trip["reasons"])

    # Head-500 malformed > 1% triggers even when full malformed <= 8%.
    head_trip = v2gpu.evaluate_circuit_breaker(
        n_processed=100,
        n_errors=0,
        n_syntax_valid_tokens=9700,
        n_total_tokens=10000,
        n_head_valid_tokens=4900,
        n_head_total_tokens=5000,
        min_tasks=20,
    )
    assert head_trip["triggered"] is True
    assert any("head500_malformed_token_rate" in r for r in head_trip["reasons"])

    # Full malformed > 8% triggers even when head-500 is spotless.
    full_trip = v2gpu.evaluate_circuit_breaker(
        n_processed=100,
        n_errors=0,
        n_syntax_valid_tokens=9100,
        n_total_tokens=10000,
        n_head_valid_tokens=5000,
        n_head_total_tokens=5000,
        min_tasks=20,
    )
    assert full_trip["triggered"] is True
    assert any("malformed_token_rate=" in r for r in full_trip["reasons"])


def test_evaluate_v2_g2_decisions_branching_and_anti_hype_contract() -> None:
    """Verify PASS/PARTIAL/FAIL branching and anti-hype non-additive residual nomenclature."""

    def _make_b1(
        pds: float, sp150: float, base_p: float, rpe_p: float, k562_p: float, td_med: float
    ) -> dict[str, Any]:
        return {
            "intra_context_primary_direct_plus_ensg": {
                "rpe1": {
                    "pds": {"residual_delta_cosine": {"mean_pds": pds}},
                    "delta_correlations": {
                        "residual_delta": {"spearman_top150_exp_degs": {"mean": sp150}},
                        "wilcoxon_vs_mean_delta_global_baseline": {
                            "predicted_lfc_gt_baseline_spearman_top150": {"pvalue": base_p}
                        },
                    },
                }
            },
            "cell_context_specificity_primary_direct_plus_ensg": {
                "wilcoxon_paired_specificity_tests": {
                    "rpe1_pred_gt_k562_pred_on_real_rpe1_res_spearman_top150": {"pvalue": rpe_p},
                    "k562_pred_gt_rpe1_pred_on_real_k562_res_spearman_top150": {"pvalue": k562_p},
                },
                "tissue_difference_row_robust_z_residual_delta": {
                    "top300_tissue_divergent_spearman": {"median": td_med},
                    "wilcoxon_top300_spearman_gt_zero": {
                        "pvalue": 0.001 if td_med > 0.1 else 0.5
                    },
                },
            },
            "secondary_rpe1_drug_stage1_only_probe": {
                "symmetric_i_neq_j_vs_intra_noise": {
                    "top50_rbo_09_norm": {
                        "cross_i_neq_j": {"median": 0.05},
                        "intra_tahoe_native_i_lt_j": {"median": 0.25},
                        "wilcoxon_cross_lt_intra_tahoe_native": {"pvalue": 0.002},
                    },
                    "w_bar_cosine": {
                        "wilcoxon_cross_lt_intra_tahoe_native": {"pvalue": 0.002},
                    },
                }
            },
        }

    def _make_b2(
        cos_ret: float, rbo_ret: float, min_ret: float, dom: float, ols_rho: float, ols_p: float
    ) -> dict[str, Any]:
        return {
            "order_invariance": {
                "metrics": {
                    "residual_delta_cosine": {"retention_vs_ceiling": {"median": cos_ret}},
                    "top50_rbo_09_norm": {"retention_vs_ceiling": {"median": rbo_ret}},
                }
            },
            "overall": {
                "dual_component_retention": {
                    "min_retention_sign_match": {"median": min_ret},
                    "dominance_ratio_sign_match": {"median": dom},
                },
                "nonadditive_reproducibility_disjoint_i_neq_j": {
                    "residual_delta": {
                        "res_ols": {
                            "active_union_degs_spearman_per_pair_median": {"median": ols_rho},
                            "wilcoxon_active_union_spearman_gt_zero": {"pvalue": ols_p},
                            "full_vocab_spearman_per_pair_median": {"median": ols_rho * 0.8},
                            "wilcoxon_full_spearman_gt_zero": {"pvalue": ols_p},
                        }
                    }
                },
            },
        }

    def _make_c(
        cos_ratio: float,
        cos_p: float,
        fmt_amp: float,
        gt_glob: float,
        mono_p: float,
        fc_rho: float,
        fc_p: float,
        m2_p: float,
    ) -> dict[str, Any]:
        return {
            "dose_blindness_symmetric_i_neq_j": {
                "global": {
                    "one_minus_cos_residual_delta": {
                        "inter_dose_pairs": {
                            "0.05_vs_5.0": {
                                "median_ratio_vs_intra_0_5_uM": cos_ratio,
                                "wilcoxon_inter_gt_intra_0_5_uM": {"pvalue": cos_p},
                            }
                        }
                    },
                    "l2_residual_delta": {
                        "inter_dose_pairs": {
                            "0.05_vs_5.0": {
                                "median_ratio_vs_intra_0_5_uM": 1.0,
                                "wilcoxon_inter_gt_intra_0_5_uM": {"pvalue": 0.5},
                            }
                        }
                    },
                }
            },
            "format_string_control_5_vs_5_0_uM": {
                "symmetric_i_neq_j_distance_comparison": {
                    "one_minus_cos_residual_delta": {
                        "median_ratio_cross_over_intra_5_uM": 1.0,
                        "wilcoxon_cross_gt_intra_5_uM": {"pvalue": 0.5},
                    }
                },
                "amplitude_comparison": {
                    "l2_norm_residual_delta": {"median_ratio_5_0_over_5": fmt_amp}
                },
            },
            "amplitude_monotonicity_by_stratum": {
                "global": {
                    "l2_norm_residual_delta": {
                        "gt_5_over_005_rate": gt_glob,
                        "wilcoxon_005_less_5": {"pvalue": mono_p},
                    }
                },
                "intracellular_oncology": {
                    "l2_norm_residual_delta": {
                        "gt_5_over_005_rate": gt_glob,
                        "wilcoxon_005_less_5": {"pvalue": mono_p},
                    }
                },
            },
            "tahoe_100m_concordance": {
                "fold_change_5_over_005_correlation": {
                    "global": {
                        "l2_norm_residual_delta": {"spearman": {"rho": fc_rho, "pvalue": fc_p}}
                    },
                    "intracellular_oncology": {
                        "l2_norm_residual_delta": {"spearman": {"rho": fc_rho, "pvalue": fc_p}}
                    },
                },
                "dual_scale_3x3_dose_matrix": {
                    "residual_delta": {
                        "pooled_across_doses_col_then_row_zscore": {
                            "paired_dose_specificity_tests": {
                                "pred_high_gt_pred_low_on_real_high_cosine": {"pvalue": m2_p}
                            }
                        }
                    }
                },
            },
        }

    # Case 1: All PASS -> B overall PASS, anti-hype classification & wet-lab flag verified.
    d_pass = v2gpu.evaluate_v2_g2_decisions(
        gate_b1=_make_b1(0.75, 0.45, 0.001, 0.001, 0.001, 0.30),
        gate_b2a=_make_b2(0.95, 0.90, 0.48, 0.20, 0.35, 0.001),
        gate_b2b=_make_b2(0.97, 0.95, 0.50, 0.18, 0.44, 0.001),
        gate_c=_make_c(1.8, 1e-6, 1.01, 0.78, 0.001, 0.55, 0.001, 1e-5),
    )
    assert d_pass["gate_b1_verdict"]["verdict"] == "PASS"
    assert d_pass["gate_b2a_verdict"]["verdict"] == "PASS"
    assert d_pass["gate_b2b_verdict"]["verdict"] == "PASS"
    assert d_pass["gate_b2b_verdict"]["classification"] == "reproducible_nonadditive_model_residual"
    assert d_pass["gate_b2b_verdict"]["wet_lab_combinatorial_ground_truth_benchmarked"] is False
    assert d_pass["gate_b_overall_verdict"]["verdict"] == "PASS"
    assert d_pass["gate_c_verdict"]["verdict"] == "PASS"
    assert "wet-lab" in d_pass["v0_2_architectural_implication"]["combinatorial_dual_drug_b2b"]

    # Case 2: B2a PARTIAL (linear_composition_only), C PARTIAL (no Tahoe concordance).
    d_partial = v2gpu.evaluate_v2_g2_decisions(
        gate_b1=_make_b1(0.65, 0.20, 0.01, 0.5, 0.5, 0.02),
        gate_b2a=_make_b2(0.92, 0.90, 0.44, 0.25, 0.12, 0.01),
        gate_b2b=_make_b2(0.95, 0.92, 0.47, 0.20, 0.40, 0.002),
        gate_c=_make_c(1.5, 0.001, 1.00, 0.70, 0.005, 0.05, 0.6, 0.5),
    )
    assert d_partial["gate_b1_verdict"]["verdict"] == "PARTIAL"
    assert d_partial["gate_b2a_verdict"]["verdict"] == "PARTIAL"
    assert d_partial["gate_b2a_verdict"]["classification"] == "linear_composition_only"
    assert d_partial["gate_b_overall_verdict"]["verdict"] == "PARTIAL"
    assert d_partial["gate_c_verdict"]["verdict"] == "PARTIAL"

    # Case 3: All FAIL.
    d_fail = v2gpu.evaluate_v2_g2_decisions(
        gate_b1=_make_b1(0.50, 0.02, 0.8, 0.5, 0.5, 0.0),
        gate_b2a=_make_b2(0.40, 0.30, 0.10, 0.80, 0.01, 0.5),
        gate_b2b=_make_b2(0.40, 0.30, 0.10, 0.80, 0.01, 0.5),
        gate_c=_make_c(1.01, 0.6, 1.30, 0.45, 0.8, 0.01, 0.9, 0.8),
    )
    assert d_fail["gate_b1_verdict"]["verdict"] == "FAIL"
    assert d_fail["gate_b2a_verdict"]["verdict"] == "FAIL"
    assert d_fail["gate_b2a_verdict"]["classification"] == "single_component_or_order_collapse"
    assert d_fail["gate_b_overall_verdict"]["verdict"] == "FAIL"
    assert d_fail["gate_c_verdict"]["verdict"] == "FAIL"


def test_reconstruct_v2_g2_profiles_enforces_strict_assay_decoder_isolation() -> None:
    """Verify native decoder routing, Stage-1-only RPE1 drug isolation, and mismatch rejection."""
    rpe1_genes = ("GENE1", "GENE2", "GENE3", "GENE4")
    k562_genes = rpe1_genes
    tahoe_genes = ("GENE1", "GENE2", "GENE3", "GENE4", "GENE5")

    class _SpyDecoder:
        def __init__(self, name: str) -> None:
            self.name = name
            self.calls: int = 0

        def reconstruct(
            self,
            stage1_lists: tuple[list[str], list[str]],
            genes: tuple[str, ...],
            ctrl_expr: np.ndarray,
            baseline: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            self.calls += 1
            pred = baseline.astype(np.float32).copy()
            up, down = stage1_lists
            gene_to_idx = {g: idx for idx, g in enumerate(genes)}
            for g in up:
                if g in gene_to_idx:
                    pred[gene_to_idx[g]] += np.float32(0.25)
            for g in down:
                if g in gene_to_idx:
                    pred[gene_to_idx[g]] = np.float32(max(0.0, float(pred[gene_to_idx[g]]) - 0.25))
            return pred, pred - baseline.astype(np.float32)

    dec_rpe1 = _SpyDecoder("rpe1")
    dec_k562 = _SpyDecoder("k562")
    dec_tahoe = _SpyDecoder("tahoe")

    ctrl_rpe1 = np.array([[1.0, 2.0, 0.5, 0.0]], dtype=np.float32)
    ctrl_k562 = np.array([[0.5, 1.5, 1.0, 0.2]], dtype=np.float32)
    ctrl_tahoe = np.array([[0.8, 0.4, 1.2, 0.3, 0.9]], dtype=np.float32)
    assets: dict[str, Any] = {
        "rpe1_genes": rpe1_genes,
        "k562_controls": ControlsDataset(
            dataset_name="k562",
            genes=k562_genes,
            cell_ids=("k562_c0",),
            expression_matrix=ctrl_k562,
            umi_sums=np.array([12142.0], dtype=np.float64),
        ),
        "tahoe_controls": ControlsDataset(
            dataset_name="tahoe",
            genes=tahoe_genes,
            cell_ids=("tahoe_c0",),
            expression_matrix=ctrl_tahoe,
            umi_sums=np.array([1543.0], dtype=np.float64),
        ),
        "decoders": {"rpe1": dec_rpe1, "k562": dec_k562, "tahoe": dec_tahoe},
        "mean_deltas": {
            "rpe1": {g: 0.0 for g in rpe1_genes},
            "k562": {g: 0.0 for g in k562_genes},
            "tahoe": {g: 0.0 for g in tahoe_genes},
        },
    }
    rpe1_npz: dict[str, np.ndarray] = {
        "rpe1_genes": np.array(rpe1_genes, dtype=object),
        "ctrl_matrix": ctrl_rpe1,
        "baseline_matrix": ctrl_rpe1.copy(),
    }

    manifest_ok = {
        "tasks": [
            {
                "task_id": "t_rpe1",
                "prompt_sha256": "h_rpe1",
                "subgate": "b1_rpe1_crispr",
                "branch": "rpe1_crispr",
                "decoder_name": "rpe1",
                "gene_symbol": "GENE1",
                "repeat_idx": 0,
                "cell_idx": 0,
            },
            {
                "task_id": "t_k562",
                "prompt_sha256": "h_k562",
                "subgate": "b1_k562_crispr",
                "branch": "k562_crispr",
                "decoder_name": "k562",
                "gene_symbol": "GENE1",
                "repeat_idx": 0,
                "cell_idx": 0,
            },
            {
                "task_id": "t_rpe1_drug",
                "prompt_sha256": "h_rpe1_drug",
                "subgate": "b1_rpe1_drug_stage1_only",
                "branch": "rpe1_renorm",
                "decoder_name": "none_stage1_only",
                "panel_key": "imatinib",
                "repeat_idx": 0,
                "cell_idx": 0,
            },
            {
                "task_id": "t_tahoe_drug",
                "prompt_sha256": "h_tahoe_drug",
                "subgate": "c_dose_0_5_uM",
                "branch": "tahoe_native",
                "decoder_name": "tahoe",
                "panel_key": "imatinib",
                "repeat_idx": 0,
                "cell_idx": 0,
            },
        ]
    }
    records_ok = [
        {
            "task_id": t["task_id"],
            "prompt_sha256": t["prompt_sha256"],
            "raw_text": "+GENE1 -GENE2",
            "generated_token_count": 4,
            "error": None,
        }
        for t in manifest_ok["tasks"]
    ]

    rec_out = v2gpu._reconstruct_v2_g2_profiles(
        manifest=manifest_ok, output_records=records_ok, assets=assets, rpe1_npz=rpe1_npz
    )
    assert dec_rpe1.calls == 1
    assert dec_k562.calls == 1
    assert dec_tahoe.calls == 1
    audit = rec_out["reconstruction_audit"]
    assert audit["b1_rpe1_drug_stage1_only_stage2_decoded"] is False
    assert audit["n_stage1_only_tasks"] == 1
    assert audit["n_stage2_decoded_tasks"] == 3
    assert audit["decoder_usage_by_subgate"]["b1_rpe1_drug_stage1_only"] == ["none_stage1_only"]
    s1_prof = rec_out["profiles"]["b1_rpe1_drug_stage1_only"]["imatinib"]
    assert s1_prof["mean_residual_delta"] is None
    assert s1_prof["mean_predicted_lfc"] is None

    # Cross-assay decoder violation (e.g., tahoe decoder on RPE1 Stage-1-only drug) MUST raise!
    manifest_bad = {
        "tasks": [
            {
                "task_id": "t_bad",
                "prompt_sha256": "h_bad",
                "subgate": "b1_rpe1_drug_stage1_only",
                "branch": "rpe1_renorm",
                "decoder_name": "tahoe",
                "panel_key": "imatinib",
                "repeat_idx": 0,
                "cell_idx": 0,
            }
        ]
    }
    records_bad = [
        {
            "task_id": "t_bad",
            "prompt_sha256": "h_bad",
            "raw_text": "+GENE1 -GENE2",
            "generated_token_count": 4,
            "error": None,
        }
    ]
    with pytest.raises(ValueError, match="Decoder contract violation"):
        v2gpu._reconstruct_v2_g2_profiles(
            manifest=manifest_bad, output_records=records_bad, assets=assets, rpe1_npz=rpe1_npz
        )
