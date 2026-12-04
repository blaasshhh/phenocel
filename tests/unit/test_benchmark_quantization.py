"""Zero-GPU / Zero-Modal unit tests for ``scripts/benchmark_quantization.py``."""

from __future__ import annotations

import ast
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_quantization as bq  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers & Self-Contained Synthetic 50-Perturbation Fixture
# ---------------------------------------------------------------------------


def _make_synthetic_50_panel_env(tmp_path: Path) -> dict[str, Path]:
    """Create tiny self-contained catalogs + CellGemma artifacts for all 50 panel anchors."""
    rng = np.random.default_rng(202605)

    crispr_genes = list(bq.PANEL_K562_CRISPR_GENES)  # 10 genes
    extra_shared = [f"GENE{i:03d}" for i in range(60)]
    shared_genes = crispr_genes + extra_shared  # 70 shared genes
    tahoe_only = [f"TONLY{i:02d}" for i in range(6)]
    k562_only = [f"KONLY{i:02d}" for i in range(5)]
    tahoe_genes = shared_genes + tahoe_only  # 76 genes
    k562_genes = shared_genes + k562_only  # 75 genes

    def _make_cells(n_cells: int, n_genes: int, target_umi: float) -> list[dict[str, Any]]:
        cells = []
        for idx in range(n_cells):
            raw = rng.uniform(0.2, 12.0, size=n_genes).astype(np.float64)
            scaled = raw * (target_umi / float(raw.sum()))
            cells.append(
                {
                    "cell_id": f"cell_{idx}",
                    "expression": np.log1p(scaled).astype(np.float32).tolist(),
                }
            )
        return cells

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "controls_sample.json").write_text(
        json.dumps(
            {
                "tahoe": {"genes": tahoe_genes, "cells": _make_cells(6, len(tahoe_genes), 1543.0)},
                "k562": {"genes": k562_genes, "cells": _make_cells(6, len(k562_genes), 12142.0)},
            }
        ),
        encoding="utf-8",
        newline="\n",
    )

    kg_payload = {
        g: f"{g}\n{g} encodes a verified human cancer signaling target expressed in K562 cells."
        for g in crispr_genes
    }
    (artifacts_dir / "kg_sentences.json").write_text(
        json.dumps(kg_payload), encoding="utf-8", newline="\n"
    )

    fixtures_decoders = REPO_ROOT / "tests" / "fixtures" / "decoders"
    # Give tahoe and k562 distinct mean_delta_global offsets so the b - c stratum bias is real!
    for dec_name, g_list, shift in (("tahoe", tahoe_genes, 0.08), ("k562", k562_genes, -0.09)):
        dec_dir = artifacts_dir / "decoders" / dec_name
        dec_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fixtures_decoders / dec_name / "config.json", dec_dir / "config.json")
        shutil.copy2(
            fixtures_decoders / dec_name / "model.safetensors",
            dec_dir / "model.safetensors",
        )
        mean_deltas = {g: float(shift + rng.uniform(-0.02, 0.02)) for g in g_list}
        (dec_dir / "mean_delta_global.json").write_text(
            json.dumps(mean_deltas), encoding="utf-8", newline="\n"
        )

    # Build catalog covering all required anchors + 20 extra distinct-MoA core_clinical drugs.
    anchor_names = list(
        dict.fromkeys(
            bq.PANEL_TAHOE_EGFR_MAPK_ANCHORS
            + bq.PANEL_TAHOE_B2_S1B_ANCHORS
            + bq.PANEL_K562_B2_DRUGS
            + bq.PANEL_K562_DISTRACTOR_DRUGS
        )
    )
    drug_rows: list[dict[str, Any]] = []
    for idx, dname in enumerate(anchor_names):
        tier = "benchmark_anchor" if dname == "jq1-(+)" else "core_clinical"
        ik = f"ANCHOR{idx:08d}-UHFFFAOYSA-N"
        drug_rows.append(
            {
                "perturbation_id": f"drug_{ik}",
                "drug_name": dname,
                "broad_pert_iname": dname,
                "benchmark_alias": None,
                "smiles_canonical": f"CC(=O)N{'C' * (idx % 5 + 1)}",
                "inchikey": ik,
                "clinical_phase": "Launched",
                "inclusion_tier": tier,
                "moa": f"anchor_moa_{idx:02d}",
                "moa_list": [f"anchor_moa_{idx:02d}"],
                "known_targets": [],
                "merged_synonyms": [],
            }
        )
    for idx in range(20):
        ik = f"DIVMOA{idx:08d}-UHFFFAOYSA-N"
        drug_rows.append(
            {
                "perturbation_id": f"drug_{ik}",
                "drug_name": f"diverse_drug_{idx:02d}",
                "broad_pert_iname": f"diverse_drug_{idx:02d}",
                "benchmark_alias": None,
                "smiles_canonical": f"c1ccccc1{'C' * (idx % 4 + 1)}",
                "inchikey": ik,
                "clinical_phase": "Launched",
                "inclusion_tier": "core_clinical",
                "moa": f"diverse_moa_{idx:02d}",
                "moa_list": [f"diverse_moa_{idx:02d}"],
                "known_targets": [],
                "merged_synonyms": [],
            }
        )

    crispr_rows = [
        {
            "perturbation_id": f"crispr_{g}",
            "gene_symbol": g,
            "is_benchmark2_positive": True,
        }
        for g in crispr_genes
    ]

    catalog_dir = tmp_path / "catalogs"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(drug_rows), catalog_dir / "catalog_drugs_v0.1.parquet")
    pq.write_table(pa.Table.from_pylist(crispr_rows), catalog_dir / "catalog_crispr_v0.1.parquet")

    return {
        "artifacts_dir": artifacts_dir,
        "catalog_dir": catalog_dir,
        "work_dir": tmp_path / "s3b_work",
        "output_path": tmp_path / "s3b_gate5_quantization.json",
    }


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
# 1. Hygiene: Modal 1.7.0, AST, Zero-PyTorch, LF line endings, BNB_SKIP_MODULES
# ---------------------------------------------------------------------------


def test_script_hygiene_modal170_zero_heavy_imports_and_lf() -> None:
    script_path = SCRIPTS_DIR / "benchmark_quantization.py"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "benchmark_quantization.py must use LF line endings only"

    source = raw_bytes.decode("utf-8")
    tree = ast.parse(source)

    # 1. NO `from __future__ import annotations` anywhere (Modal 1.7.0 invariant).
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            imported = {alias.name for alias in node.names}
            assert "annotations" not in imported, (
                "from __future__ import annotations is forbidden in Modal 1.7.0 scripts"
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

    # 3. ZERO unconditional top-level imports of heavy/host-only packages.
    forbidden_top = {
        "torch",
        "transformers",
        "bitsandbytes",
        "accelerate",
        "modal",
        "pandas",
        "psutil",
        "phenocel",
        "pyarrow",
        "scipy",
        "huggingface_hub",
    }
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_top, (
                    f"Forbidden unconditional top-level import: {root}"
                )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            root = stmt.module.split(".")[0]
            assert root not in forbidden_top, f"Forbidden unconditional top-level import: {root}"

    # 4. Runtime import check in a clean Python subprocess (zero torch/transformers/modal).
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
                "import benchmark_quantization; "
                "bad = [m for m in ('torch','transformers','bitsandbytes','accelerate',"
                "'modal','pandas','psutil') if m in sys.modules]; "
                "assert not bad, f'Leaked imports: {bad}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # 5. Verified Gemma4ForCausalLM skip modules list includes lm_head + embeddings + PLE.
    required_skip = {
        "lm_head",
        "embed_tokens",
        "embed_tokens_per_layer",
        "per_layer_model_projection",
        "per_layer_input_gate",
        "per_layer_projection",
    }
    assert required_skip.issubset(set(bq.BNB_SKIP_MODULES))


# ---------------------------------------------------------------------------
# 2. Adjustment #2: Independent deterministic seeds per config
# ---------------------------------------------------------------------------


def test_independent_seeds_across_configs() -> None:
    sha = "a" * 64
    task_seeds = {
        cfg: bq.compute_config_task_seed(cfg, sha, 0) for cfg in bq.RUN_CONFIG_NAMES
    }
    assert len(set(task_seeds.values())) == len(bq.RUN_CONFIG_NAMES)
    # Deterministic on repeat call, distinct across repeat_idx.
    assert bq.compute_config_task_seed("bf16_ref", sha, 0) == task_seeds["bf16_ref"]
    assert bq.compute_config_task_seed("bf16_ref", sha, 1) != task_seeds["bf16_ref"]

    batch_seeds = {
        cfg: bq.compute_config_batch_seed(cfg, 0, sha) for cfg in bq.RUN_CONFIG_NAMES
    }
    assert len(set(batch_seeds.values())) == len(bq.RUN_CONFIG_NAMES)
    assert bq.compute_config_batch_seed("int8", 0, sha, sub_batch_tag="L") != batch_seeds["int8"]


# ---------------------------------------------------------------------------
# 3. Adjustment #1: Decontaminated intra-stratum PDS & collapsed-model 0.500 check
# ---------------------------------------------------------------------------


def test_pds_exact_match_and_collapsed_zero_residual_equals_half() -> None:
    rng = np.random.default_rng(7)
    ref_tahoe = rng.normal(0.0, 0.4, size=(25, 40))
    ref_k562_d = rng.normal(0.0, 0.4, size=(15, 35))
    ref_k562_c = rng.normal(0.0, 0.4, size=(10, 35))

    ref_by_s = {
        "tahoe_solid": ref_tahoe,
        "k562_drugs": ref_k562_d,
        "k562_crispr": ref_k562_c,
    }
    # Exact match -> PDS = 1.0 under both L1 and cosine.
    exact = bq.compute_stratified_pds(ref_by_s, ref_by_s, center_stratum_mean=False)
    assert exact["weighted_mean_pds_l1"] == pytest.approx(1.0, abs=1e-12)
    assert exact["weighted_mean_pds_cosine"] == pytest.approx(1.0, abs=1e-12)
    assert exact["weighted_top1_accuracy_l1"] == pytest.approx(1.0, abs=1e-12)

    # Collapsed zero-residual model -> exact 0.500 chance under BOTH L1 and cosine!
    zeros_by_s = {s: np.zeros_like(m) for s, m in ref_by_s.items()}
    collapsed = bq.compute_stratified_pds(zeros_by_s, ref_by_s, center_stratum_mean=False)
    assert collapsed["weighted_mean_pds_l1"] == pytest.approx(0.5, abs=1e-12)
    assert collapsed["weighted_mean_pds_cosine"] == pytest.approx(0.5, abs=1e-12)

    # Stratum-centered LFC with large constant stratum shift (b - c):
    # Collapsed model gets exact 0.500 on centered intra-stratum, but ~0.816 on pooled uncentered!
    shift_t = np.full((1, 30), 0.5)
    shift_kd = np.full((1, 30), -0.5)
    shift_kc = np.full((1, 30), 1.5)
    res_t = rng.normal(0.0, 0.05, size=(25, 30))
    res_kd = rng.normal(0.0, 0.05, size=(15, 30))
    res_kc = rng.normal(0.0, 0.05, size=(10, 30))

    ref_lfc_by_s = {
        "tahoe_solid": shift_t + res_t,
        "k562_drugs": shift_kd + res_kd,
        "k562_crispr": shift_kc + res_kc,
    }
    collapsed_lfc_by_s = {
        "tahoe_solid": np.repeat(shift_t, 25, axis=0),
        "k562_drugs": np.repeat(shift_kd, 15, axis=0),
        "k562_crispr": np.repeat(shift_kc, 10, axis=0),
    }
    centered_collapsed = bq.compute_stratified_pds(
        collapsed_lfc_by_s, ref_lfc_by_s, center_stratum_mean=True
    )
    assert centered_collapsed["weighted_mean_pds_l1"] == pytest.approx(0.5, abs=1e-12)
    assert centered_collapsed["weighted_mean_pds_cosine"] == pytest.approx(0.5, abs=1e-12)

    pooled_ref = np.vstack(
        [ref_lfc_by_s["tahoe_solid"], ref_lfc_by_s["k562_drugs"], ref_lfc_by_s["k562_crispr"]]
    )
    pooled_col = np.vstack(
        [
            collapsed_lfc_by_s["tahoe_solid"],
            collapsed_lfc_by_s["k562_drugs"],
            collapsed_lfc_by_s["k562_crispr"],
        ]
    )
    pooled_bias = bq.compute_pds_matrix(pooled_col, pooled_ref, metric="l1")
    # Expected biased pooled PDS for 25/15/10 exact stratum separation: ~0.8163!
    assert pooled_bias["mean_pds"] > 0.80


# ---------------------------------------------------------------------------
# 4. RBO_0.9 (norm & raw), Signed Jaccard, DES, Delta Correlations, Greedy Fidelity
# ---------------------------------------------------------------------------


def test_rbo_signed_jaccard_des_and_zero_abs_pearson() -> None:
    vocab = [f"G{i:03d}" for i in range(100)]
    tokens = [f"+G{i:03d}" if i % 2 == 0 else f"-G{i:03d}" for i in range(50)]
    rbo_norm, rbo_raw = bq.rank_biased_overlap_both(tokens, tokens, p=0.9, depth=50)
    assert rbo_norm == pytest.approx(1.0, abs=1e-12)
    assert rbo_raw == pytest.approx(1.0 - (0.9**50), abs=1e-12)
    assert bq.signed_jaccard(tokens, tokens, top_k=50) == pytest.approx(1.0, abs=1e-12)

    flipped = [f"-{t[1:]}" if t.startswith("+") else f"+{t[1:]}" for t in tokens]
    rbo_flip_n, rbo_flip_r = bq.rank_biased_overlap_both(tokens, flipped, p=0.9, depth=50)
    assert rbo_flip_n == 0.0
    assert rbo_flip_r == 0.0
    assert bq.signed_jaccard(tokens, flipped, top_k=50) == 0.0

    rng = np.random.default_rng(11)
    ref_res = rng.normal(0.0, 0.3, size=len(vocab))
    ref_lfc = ref_res + 0.1
    ref_w = {
        vocab[i]: (1.0 / math.log2(i + 2)) * (1.0 if ref_res[i] > 0 else -1.0)
        for i in range(40)
    }

    same_m = bq.compute_perturbation_delta_and_des_metrics(
        q_residual_delta=ref_res,
        ref_residual_delta=ref_res,
        q_lfc=ref_lfc,
        ref_lfc=ref_lfc,
        q_w_bar=ref_w,
        ref_w_bar=ref_w,
        gene_vocab=vocab,
    )
    assert same_m["top50_rbo_09_norm"] == pytest.approx(1.0, abs=1e-12)
    assert same_m["des_stage1_directional_recovery"] == pytest.approx(1.0, abs=1e-12)
    assert same_m["residual_delta_pearson_full"] == pytest.approx(1.0, abs=1e-12)
    assert same_m["predicted_lfc_spearman_emitted_degs"] == pytest.approx(1.0, abs=1e-12)

    # Strictly forbidden: no absolute-expression Pearson key anywhere!
    for key in same_m:
        assert "predicted_expr" not in key.lower()
        assert "abs_expr" not in key.lower()
        assert "absolute_expr" not in key.lower()

    # Zero-variance vector returns 0.0, never NaN.
    zero_m = bq.compute_perturbation_delta_and_des_metrics(
        q_residual_delta=np.zeros_like(ref_res),
        ref_residual_delta=ref_res,
        q_lfc=np.zeros_like(ref_lfc),
        ref_lfc=ref_lfc,
        q_w_bar={},
        ref_w_bar=ref_w,
        gene_vocab=vocab,
    )
    assert all(math.isfinite(v) for v in zero_m.values())
    assert zero_m["residual_delta_pearson_full"] == 0.0

    # Greedy head fidelity check.
    g_ref = {
        "branch": "tahoe_native",
        "name": "imatinib",
        "token_ids": [10, 20, 30, 40],
        "raw_text": "+G000 -G001 +G002",
    }
    g_q = {
        "branch": "tahoe_native",
        "name": "imatinib",
        "token_ids": [10, 20, 99, 40],
        "raw_text": "+G000 -G001 -G002",
    }
    gf = bq.compute_greedy_fidelity(g_ref, g_q, set(vocab))
    assert gf["exact_prefix_match_tokens"] == 2
    assert gf["token_position_agreement"] == pytest.approx(0.75)
    assert gf["exact_prefix_match_genes"] == 2
    assert 0.0 < gf["top50_rbo_09_norm"] < 1.0


# ---------------------------------------------------------------------------
# 5. Stage 1 Dedup, Token Validation, Left-Padding, Trim, & OOM Halving
# ---------------------------------------------------------------------------


def test_stage1_dedup_pretok_and_oom_halving() -> None:
    up, down, stats = bq.parse_and_dedup_stage1(
        "+EGFR -MYC -EGFR +EGFR +BADGENE junk +MYC",
        {"EGFR", "MYC", "TP53"},
    )
    assert up == ["EGFR"]
    assert down == ["MYC"]
    assert set(up) & set(down) == set()
    assert stats["n_sign_conflict"] == 2
    assert stats["n_duplicate"] == 3

    # Pre-tokenization validation rejects double <bos> and length overflow.
    assert bq.validate_pretokenized_ids(
        [2, 10, 20], 2, max_new_tokens=10, max_model_len=32
    ) == [2, 10, 20]
    with pytest.raises(ValueError, match="Double <bos>"):
        bq.validate_pretokenized_ids([2, 2, 10], 2, max_new_tokens=10, max_model_len=32)
    with pytest.raises(ValueError, match="overflow"):
        bq.validate_pretokenized_ids([2, 10, 20], 2, max_new_tokens=30, max_model_len=32)

    padded, masks = bq.build_left_padded_batch([[2, 10], [2, 10, 20, 30]], pad_token_id=0)
    assert padded == [[0, 0, 2, 10], [2, 10, 20, 30]]
    assert masks == [[0, 0, 1, 1], [1, 1, 1, 1]]

    dec, cnt, reason = bq.trim_generated_token_ids(
        [11, 12, 106, 0, 0], stop_token_ids={1, 106}, pad_token_id=0, max_new_tokens=10
    )
    assert dec == [11, 12]
    assert cnt == 3
    assert reason == "eos_or_eot"

    # OOM recursive halving: fail when batch_size > 2 or item == 5; isolate item 5 cleanly.
    items = list(range(8))
    cleanups = {"n": 0}

    def _run_fn(batch: list[int], sub_tag: str) -> list[dict[str, Any]]:
        if len(batch) > 2:
            raise RuntimeError("CUDA out of memory")
        if 5 in batch:
            raise RuntimeError("Corrupted single item")
        return [{"item": x, "tag": sub_tag, "error": None} for x in batch]

    def _err_fn(item: int, exc: BaseException) -> dict[str, Any]:
        return {"item": item, "error": str(exc)}

    out = bq._run_batch_with_oom_halving(
        items,
        _run_fn,
        _err_fn,
        cleanup_fn=lambda: cleanups.__setitem__("n", cleanups["n"] + 1),
    )
    assert len(out) == 8
    assert [r["item"] for r in out] == items
    assert out[5]["error"] is not None
    assert sum(1 for r in out if r["error"] is None) == 7
    assert cleanups["n"] >= 3


# ---------------------------------------------------------------------------
# 6. Smoke Cost Projection & Gate 5 Decision Logic
# ---------------------------------------------------------------------------


def test_smoke_cost_projections_and_gate5_decision() -> None:
    def _mock_smoke(sec_per_step: float, bs: int = 50) -> dict[str, Any]:
        return {
            m: {
                "status": "ok",
                "model_load_time_s": 20.0,
                "throughput_probe": {
                    "recommended_run_batch_size": bs,
                    "sec_per_step": sec_per_step,
                    "prefill_sec": 2.0,
                },
            }
            for m in bq.QUANT_MODES
        }

    # Fast step (0.06s/step, bs=50) -> n_repeats=3 well under $3.30.
    p_fast = bq.compute_smoke_cost_projections(_mock_smoke(0.06, bs=50), gpu="L40S")
    assert p_fast["budget_status"] == "pass"
    assert p_fast["recommended_n_repeats"] == 3
    assert p_fast["by_n_repeats"]["3"]["total_projected_gross_usd"] <= bq.RECOMMEND_N3_MAX_USD

    # Moderate step (0.095s/step, bs=25) -> n=3 > $3.30, n=2 <= $3.80 -> recommend n=2.
    p_mid = bq.compute_smoke_cost_projections(_mock_smoke(0.095, bs=25), gpu="L40S")
    assert p_mid["budget_status"] == "pass"
    assert p_mid["recommended_n_repeats"] == 2
    assert p_mid["by_n_repeats"]["2"]["total_projected_gross_usd"] <= bq.HARD_BUDGET_CAP_USD

    # Length-bucketed static batching places shortest tahoe_native first, then tahoe_renorm
    # ahead of k562_crispr without dropping any task.
    sample_tasks = [
        {
            "branch": "k562_crispr",
            "repeat_idx": 0,
            "perturbation_id": "crispr_ABL1",
            "expected_gen_tokens": 1200,
        },
        {
            "branch": "tahoe_native",
            "repeat_idx": 0,
            "perturbation_id": "drug_LONG",
            "expected_gen_tokens": 3900,
        },
        {
            "branch": "tahoe_renorm",
            "repeat_idx": 0,
            "perturbation_id": "drug_K1",
            "expected_gen_tokens": 2500,
        },
        {
            "branch": "tahoe_native",
            "repeat_idx": 0,
            "perturbation_id": "drug_SHORT",
            "expected_gen_tokens": 700,
        },
    ]
    batches = bq.order_tasks_for_length_bucketed_batches(sample_tasks, batch_size=2)
    assert len(batches) == 2
    assert [t["perturbation_id"] for t in batches[0]] == ["drug_SHORT", "drug_LONG"]
    assert [t["perturbation_id"] for t in batches[1]] == ["drug_K1", "crispr_ABL1"]

    # Very slow step (0.35s/step, bs=25) -> fails budget check!
    p_slow = bq.compute_smoke_cost_projections(_mock_smoke(0.35, bs=25), gpu="L40S")
    assert p_slow["budget_status"] == "exceeds_cap"
    assert p_slow["recommended_n_repeats"] is None

    # Incomplete smoke configs -> explicit incomplete_smoke status.
    partial = _mock_smoke(0.06, bs=25)
    partial["int8"] = {"status": "failed", "error": "oom"}
    p_inc = bq.compute_smoke_cost_projections(partial, gpu="L40S")
    assert p_inc["budget_status"] == "incomplete_smoke"
    assert p_inc["recommended_n_repeats"] is None

    # Gate 5 decision: stochastic ceiling RBO < 0.75 -> literal=bf16_only, relative=nf4/int8.
    def _cfg_m(pds: float, rbo: float, sp: float) -> dict[str, Any]:
        return {
            "primary_pds_residual_delta": {
                "weighted_mean_pds_l1": pds,
                "weighted_mean_pds_cosine": pds,
            },
            "stage1_ordinal": {"top50_rbo_09_norm_mean": rbo},
            "delta_and_des": {"residual_delta_spearman_emitted_degs_mean": sp},
        }

    dec = bq.evaluate_gate5_decision(
        {
            "bf16_ceiling": _cfg_m(0.92, 0.55, 0.80),
            "int8": _cfg_m(0.90, 0.53, 0.78),  # >=90% of ceiling on all 3
            "nf4": _cfg_m(0.75, 0.40, 0.60),  # <90% of ceiling
        }
    )
    assert dec["stochastic_ceiling_bf16_vs_bf16"]["ceiling_below_literal_rbo_075"] is True
    assert dec["literal_gate5_recommendation"] == "bf16_only"
    assert dec["relative_ceiling_recommendation"] == "int8"
    assert dec["recommended_local_quantization"] == "int8"


# ---------------------------------------------------------------------------
# 7. E2E Offline Plan + Analyze on Synthetic 50-Perturbation Panel
# ---------------------------------------------------------------------------


def test_plan_and_analyze_e2e_offline_50_panel(tmp_path: Path) -> None:
    env = _make_synthetic_50_panel_env(tmp_path)

    plan_res = bq.plan_gate5_panel(
        catalog_dir=env["catalog_dir"],
        s2b_templates_path=None,
        work_dir=env["work_dir"],
        artifacts_dir=env["artifacts_dir"],
        n_planned_repeats=3,
    )
    assert plan_res["n_perturbations"] == 50
    assert plan_res["stratum_counts"] == {
        "tahoe_solid": 25,
        "k562_drugs": 15,
        "k562_crispr": 10,
    }
    assert plan_res["n_prompts_sha256_verified"] == 150
    assert plan_res["templates_subset_bytes"] < 1024 * 1024

    panel_manifest = json.loads((env["work_dir"] / "panel_manifest.json").read_text("utf-8"))
    templates = json.loads((env["work_dir"] / "templates_subset.json").read_text("utf-8"))
    vocabs = bq.get_template_gene_vocabs(templates)

    # Synthesize realistic distinct Stage 1 signatures per perturbation & config.
    runs_dir = env["work_dir"] / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12345)

    pert_base_lists: dict[str, list[str]] = {}
    for p_idx, pert in enumerate(panel_manifest["perturbations"]):
        pkey = f"{pert['context_id']}|{pert['perturbation_id']}"
        g_vocab = vocabs["tahoe"] if pert["decoder_name"] == "tahoe" else vocabs["k562"]
        perm = rng.permutation(len(g_vocab))[:30]
        pert_base_lists[pkey] = [
            f"+{g_vocab[int(g)]}" if (k + p_idx) % 2 == 0 else f"-{g_vocab[int(g)]}"
            for k, g in enumerate(perm)
        ]

    noise_swaps = {"bf16_ref": 0, "bf16_ceiling": 2, "int8": 3, "nf4": 10}
    for cfg_name in bq.RUN_CONFIG_NAMES:
        tasks = bq.expand_panel_tasks(panel_manifest, n_repeats=2, config_name=cfg_name)
        recs: list[dict[str, Any]] = []
        for t in tasks:
            pkey = f"{t['context_id']}|{t['perturbation_id']}"
            toks = list(pert_base_lists[pkey])
            # Perturb tail slightly depending on config noise level.
            n_swap = noise_swaps[cfg_name]
            for s_i in range(n_swap):
                a_i = len(toks) - 1 - (s_i % len(toks))
                b_i = (a_i - 1) % len(toks)
                toks[a_i], toks[b_i] = toks[b_i], toks[a_i]
            recs.append(
                {
                    "task_id": t["task_id"],
                    "config_name": cfg_name,
                    "context_id": t["context_id"],
                    "branch": t["branch"],
                    "decoder_name": t["decoder_name"],
                    "perturbation_id": t["perturbation_id"],
                    "name": t["name"],
                    "repeat_idx": t["repeat_idx"],
                    "cell_idx": t["cell_idx"],
                    "prompt_sha256": t["prompt_sha256"],
                    "generated_token_count": len(toks) * 2,
                    "finish_reason": "eos_or_eot",
                    "raw_text": " ".join(toks),
                    "error": None,
                }
            )
        bq.append_jsonl_records(runs_dir / f"{cfg_name}.jsonl", recs)

    report = bq.run_gate5_analysis(
        input_dir=env["work_dir"],
        output_path=env["output_path"],
        indices_root=tmp_path / "no_indices",
        artifacts_dir=env["artifacts_dir"],
        n_repeats=2,
    )
    assert env["output_path"].is_file()
    assert b"\r\n" not in env["output_path"].read_bytes()

    # Verify collapsed-model chance checks: EXACT 0.500 on primary & stratum-centered!
    chk = report["collapsed_zero_residual_chance_verification"]
    assert chk["primary_intra_stratum_residual_delta_pds_l1"] == pytest.approx(0.5, abs=1e-12)
    assert chk["primary_intra_stratum_residual_delta_pds_cosine"] == pytest.approx(0.5, abs=1e-12)
    assert chk["stratum_centered_lfc_pds_l1"] == pytest.approx(0.5, abs=1e-12)
    assert chk["stratum_centered_lfc_pds_cosine"] == pytest.approx(0.5, abs=1e-12)
    # Pooled uncentered LFC shows the b - c stratum bias (> 0.65)!
    assert chk["uncentered_pooled_shared_lfc_pds_l1_biased"] > 0.65

    # High-fidelity synthetic int8 retains strong PDS & RBO.
    int8_m = report["configs_vs_bf16_ref"]["int8"]
    assert int8_m["primary_pds_residual_delta"]["weighted_mean_pds_l1"] > 0.90
    assert int8_m["stage1_ordinal"]["top50_rbo_09_norm_mean"] > 0.80
    assert "warning" in int8_m["secondary_diagnostic_pooled_lfc_with_mean_delta_bias"]

    # Zero forbidden absolute-expression Pearson keys anywhere in the JSON output!
    all_keys = _collect_all_json_keys(report)
    for key in all_keys:
        kl = key.lower()
        assert "predicted_expr_pearson" not in kl
        assert "abs_expr_pearson" not in kl
        assert "absolute_expr" not in kl


# ---------------------------------------------------------------------------
# 8. Post-Load Programmatic Audit Check (optional PyTorch test)
# ---------------------------------------------------------------------------


@pytest.mark.torch_oracle
def test_audit_quantized_model_catches_ple_and_tie_violations() -> None:
    torch = pytest.importorskip("torch")

    class _MiniAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            self.k_proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            self.v_proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
            self.o_proj = torch.nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)

    class _MiniMLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
            self.up_proj = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
            self.down_proj = torch.nn.Linear(16, 8, bias=False, dtype=torch.bfloat16)

    class _MiniLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _MiniAttn()
            self.mlp = _MiniMLP()
            self.per_layer_input_gate = torch.nn.Linear(8, 4, bias=False, dtype=torch.bfloat16)
            self.per_layer_projection = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)

    class _MiniTextModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 8, dtype=torch.bfloat16)
            self.embed_tokens_per_layer = torch.nn.Embedding(32, 8, dtype=torch.bfloat16)
            self.per_layer_model_projection = torch.nn.Linear(
                8, 8, bias=False, dtype=torch.bfloat16
            )
            self.layers = torch.nn.ModuleList([_MiniLayer(), _MiniLayer()])

    class _MiniGemma4(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Cfg", (), {"num_hidden_layers": 2})()
            self.model = _MiniTextModel()
            self.lm_head = torch.nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
            self.lm_head.weight = self.model.embed_tokens.weight  # tied

    m = _MiniGemma4()
    audit = bq.audit_quantized_model(m, "bf16", require_cuda=False)
    assert audit["passed"] is True
    assert audit["lm_head_tied_to_embed_tokens"] is True
    assert audit["counts"]["ple_total_bf16"] == 5  # 1 + 2*2

    # Must fail when require_cuda=True on CPU tensors.
    with pytest.raises(RuntimeError, match="cuda:0"):
        bq.audit_quantized_model(m, "bf16", require_cuda=True)

    # Must fail if PLE linear drifts out of bfloat16.
    m.model.layers[0].per_layer_projection = torch.nn.Linear(4, 8, bias=False, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="PLE linear"):
        bq.audit_quantized_model(m, "bf16", require_cuda=False)
