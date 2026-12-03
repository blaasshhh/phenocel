"""Zero-GPU / Zero-Modal unit tests for ``scripts/build_index_modal.py``."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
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

import build_index_modal as bim  # noqa: E402

from phenocel.inference.prompt_builder import (  # noqa: E402
    PromptBuilder,
    compute_mean_shift_baseline,
)
from phenocel.schemas import PerturbationSpec  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _make_mini_artifacts_and_catalogs(tmp_path: Path) -> dict[str, Path]:
    """Create tiny self-contained catalogs + CellGemma artifacts using real 12 KB decoders."""
    rng = np.random.default_rng(2026)

    szalai = [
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
    crispr_genes = ["ABL1", "BCR", "HDAC1", "MTOR"]
    shared_extra = [f"SHG{i:03d}" for i in range(26)]
    shared_genes = szalai + crispr_genes + shared_extra  # 40 shared genes
    tahoe_only = [f"TAHOEONLY{i:02d}" for i in range(5)]
    k562_only = [f"K562ONLY{i:02d}" for i in range(4)]

    tahoe_genes = shared_genes + tahoe_only  # 45 genes
    k562_genes = shared_genes + k562_only  # 44 genes

    def _make_cells(n_cells: int, n_genes: int, target_umi: float) -> list[dict[str, Any]]:
        cells = []
        for idx in range(n_cells):
            raw = rng.uniform(0.1, 10.0, size=n_genes).astype(np.float64)
            scaled = raw * (target_umi / float(raw.sum()))
            expr = np.log1p(scaled).astype(np.float32).tolist()
            cells.append({"cell_id": f"cell_{idx}", "expression": expr})
        return cells

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    controls_payload = {
        "tahoe": {"genes": tahoe_genes, "cells": _make_cells(6, len(tahoe_genes), 1543.0)},
        "k562": {"genes": k562_genes, "cells": _make_cells(6, len(k562_genes), 12142.0)},
    }
    (artifacts_dir / "controls_sample.json").write_text(
        json.dumps(controls_payload), encoding="utf-8", newline="\n"
    )

    kg_payload = {
        g: f"{g}\n{g} encodes an essential human cancer signaling protein in K562 cells."
        for g in crispr_genes
    }
    (artifacts_dir / "kg_sentences.json").write_text(
        json.dumps(kg_payload), encoding="utf-8", newline="\n"
    )

    fixtures_decoders = REPO_ROOT / "tests" / "fixtures" / "decoders"
    for dec_name, g_list in (("tahoe", tahoe_genes), ("k562", k562_genes)):
        dec_dir = artifacts_dir / "decoders" / dec_name
        dec_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fixtures_decoders / dec_name / "config.json", dec_dir / "config.json")
        shutil.copy2(
            fixtures_decoders / dec_name / "model.safetensors",
            dec_dir / "model.safetensors",
        )
        mean_deltas = {g: float(rng.uniform(-0.02, 0.02)) for g in g_list}
        (dec_dir / "mean_delta_global.json").write_text(
            json.dumps(mean_deltas), encoding="utf-8", newline="\n"
        )

    # 12 drugs including all pilot anchors + diverse MoAs.
    drug_specs = [
        (
            "imatinib",
            "KTUFNOKKBVMGRW-UHFFFAOYSA-N",
            "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
            "Bcr-Abl kinase inhibitor",
        ),
        (
            "vorinostat",
            "WAEXFXRVDQXREF-UHFFFAOYSA-N",
            "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
            "HDAC inhibitor",
        ),
        (
            "everolimus",
            "HKVAMNSJSFKALM-GKUWKFKPSA-N",
            "COC1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2C(=O)O1",
            "mTOR inhibitor",
        ),
        (
            "erlotinib",
            "AAKJLRGGTJKAMG-UHFFFAOYSA-N",
            "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
            "EGFR inhibitor",
        ),
        (
            "bortezomib",
            "GXJABQQUPOEUTA-RDJZCZTQSA-N",
            "CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O",
            "proteasome inhibitor",
        ),
        (
            "dasatinib",
            "ZBNZXTGUTAYRHI-UHFFFAOYSA-N",
            "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
            "Bcr-Abl kinase inhibitor",
        ),
        (
            "metformin",
            "XZWYZXLIPXDOLR-UHFFFAOYSA-N",
            "CN(C)C(=N)N=C(N)N",
            "AMPK activator",
        ),
        (
            "celecoxib",
            "RZEKVGVHFLEQIL-UHFFFAOYSA-N",
            "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
            "COX inhibitor",
        ),
        (
            "tamoxifen",
            "NKANXQFJJICGDU-QPLCGJKRSA-N",
            "CCC(=C(c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
            "estrogen receptor antagonist",
        ),
        (
            "losartan",
            "PSIFNNKUMBGKDQ-UHFFFAOYSA-N",
            "CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1",
            "angiotensin receptor antagonist",
        ),
        (
            "ciprofloxacin",
            "MYSWGUAQZAJSOK-UHFFFAOYSA-N",
            "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
            "bacterial DNA gyrase inhibitor",
        ),
        (
            "palbociclib",
            "AHJRHEGDXFFMBM-UHFFFAOYSA-N",
            "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O",
            "CDK inhibitor",
        ),
    ]

    catalog_dir = tmp_path / "catalogs"
    catalog_dir.mkdir(parents=True, exist_ok=True)
    drug_schema = pa.schema(
        [
            pa.field("perturbation_id", pa.string(), nullable=False),
            pa.field("drug_name", pa.string(), nullable=False),
            pa.field("broad_pert_iname", pa.string(), nullable=False),
            pa.field("benchmark_alias", pa.string(), nullable=True),
            pa.field("smiles_canonical", pa.string(), nullable=False),
            pa.field("inchikey", pa.string(), nullable=False),
            pa.field("clinical_phase", pa.string(), nullable=False),
            pa.field("inclusion_tier", pa.string(), nullable=False),
            pa.field("moa", pa.string(), nullable=True),
            pa.field("moa_list", pa.list_(pa.string()), nullable=False),
            pa.field("known_targets", pa.list_(pa.string()), nullable=False),
            pa.field("merged_synonyms", pa.list_(pa.string()), nullable=False),
        ]
    )
    drug_rows = [
        {
            "perturbation_id": f"drug_{ik}",
            "drug_name": nm,
            "broad_pert_iname": nm,
            "benchmark_alias": None,
            "smiles_canonical": smi,
            "inchikey": ik,
            "clinical_phase": "Launched",
            "inclusion_tier": "core_clinical",
            "moa": moa,
            "moa_list": [moa],
            "known_targets": ["ABL1"] if nm == "imatinib" else [],
            "merged_synonyms": [],
        }
        for nm, ik, smi, moa in drug_specs
    ]
    pq.write_table(
        pa.Table.from_pylist(drug_rows, schema=drug_schema),
        catalog_dir / "catalog_drugs_v0.1.parquet",
        compression="zstd",
    )

    crispr_schema = pa.schema(
        [
            pa.field("perturbation_id", pa.string(), nullable=False),
            pa.field("gene_symbol", pa.string(), nullable=False),
            pa.field("is_benchmark2_positive", pa.bool_(), nullable=False),
        ]
    )
    crispr_rows = [
        {
            "perturbation_id": f"crispr_{g}",
            "gene_symbol": g,
            "is_benchmark2_positive": True,
        }
        for g in crispr_genes
    ]
    pq.write_table(
        pa.Table.from_pylist(crispr_rows, schema=crispr_schema),
        catalog_dir / "catalog_crispr_v0.1.parquet",
        compression="zstd",
    )

    return {"artifacts_dir": artifacts_dir, "catalog_dir": catalog_dir}


# ---------------------------------------------------------------------------
# 1. Stage 1 deduplication + cross-sign conflict resolution
# ---------------------------------------------------------------------------


def test_parse_and_dedup_stage1_first_occurrence_wins_across_both_signs() -> None:
    vocab = {"TP53", "MYC", "EGFR", "C1ORF112", "CDKN1A"}
    raw = (
        "+TP53 -MYC +TP53 -TP53 +MYC +C1orf112 +NOTINVO "
        "garbage_tok + - +EGFR -EGFR -CDKN1A -CDKN1A"
    )
    up, down, stats = bim.parse_and_dedup_stage1(raw, vocab)

    assert up == ["TP53", "C1ORF112", "EGFR"]
    assert down == ["MYC", "CDKN1A"]
    assert set(up) & set(down) == set()
    assert stats["n_unique_up"] == 3
    assert stats["n_unique_down"] == 2
    assert stats["n_duplicate"] == 5  # +TP53, -TP53, +MYC, -EGFR, -CDKN1A
    assert stats["n_sign_conflict"] == 3  # -TP53, +MYC, -EGFR
    assert stats["n_syntax_valid"] == 11  # excludes garbage_tok, +, -
    assert stats["n_vocab_valid"] == 10  # excludes +NOTINVO


# ---------------------------------------------------------------------------
# 2. Bit-exact prompt reconstruction parity with PromptBuilder
# ---------------------------------------------------------------------------


def test_reconstruct_turn_prompt_matches_prompt_builder_sha256_bit_exact() -> None:
    genes = ["EGFR", "TP53", "MYC", "ABL1"]
    ctrl = np.array([2.5, 1.2, 0.8, 0.4], dtype=np.float32)
    mean_delta = {"EGFR": 0.1, "TP53": -0.2, "MYC": 0.05, "ABL1": 0.0}
    baseline = compute_mean_shift_baseline(ctrl, genes, mean_delta)
    kg = {"ABL1": "ABL1\nABL1 encodes a non-receptor tyrosine kinase involved in CML."}

    pb = PromptBuilder(kg_sentences=kg)
    drug_spec = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="Imatinib",
        smiles="Cc1ccc(NC(=O)c2ccccc2)cc1",
        concentration_um=0.5,
    )
    expected_drug_prompt, expected_drug_sha = pb.build_with_hash(drug_spec, genes, ctrl, baseline)

    crispr_spec = PerturbationSpec(
        modality="crispr_knockdown",
        context_id="k562_aligned",
        decoder_name="k562",
        gene_symbol="ABL1",
    )
    expected_crispr_prompt, expected_crispr_sha = pb.build_with_hash(
        crispr_spec, genes, ctrl, baseline
    )

    from phenocel.inference.prompt_builder import format_top_genes

    templates = {
        "preamble": bim.PREAMBLE,
        "cell_templates": {
            "tpl_0": {
                "source_genes": format_top_genes(ctrl, genes, k=1000),
                "baseline_genes": format_top_genes(baseline, genes, k=1000),
            }
        },
        "kg_sentences": kg,
    }

    drug_task = {
        "task_id": "t1",
        "modality": "small_molecule",
        "drug_name": "Imatinib",
        "smiles": "Cc1ccc(NC(=O)c2ccccc2)cc1",
        "concentration_um": 0.5,
        "template_key": "tpl_0",
        "prompt_sha256": expected_drug_sha,
    }
    assert bim.reconstruct_turn_prompt(drug_task, templates) == expected_drug_prompt

    crispr_task = {
        "task_id": "t2",
        "modality": "crispr_knockdown",
        "gene_symbol": "ABL1",
        "template_key": "tpl_0",
        "prompt_sha256": expected_crispr_sha,
    }
    assert bim.reconstruct_turn_prompt(crispr_task, templates) == expected_crispr_prompt

    # Tampered SHA-256 MUST fail loudly before tokenization.
    tampered = dict(drug_task, prompt_sha256="0" * 64)
    with pytest.raises(ValueError, match="Prompt SHA-256 mismatch"):
        bim.reconstruct_turn_prompt(tampered, templates)

    # Bare gene symbol in kg_sentences MUST fail loudly.
    bad_templates = dict(templates, kg_sentences={"ABL1": "ABL1"})
    with pytest.raises(ValueError, match="bare gene symbol"):
        bim.reconstruct_turn_prompt(crispr_task, bad_templates, verify_sha256=False)


# ---------------------------------------------------------------------------
# 3. Pre-tokenization single-<bos> & max_model_len=12288 overflow rejection
# ---------------------------------------------------------------------------


def test_validate_pretokenized_ids_enforces_single_bos_and_max_model_len() -> None:
    bos = 2
    valid = [bos, 10, 20, 30]
    checked = bim.validate_pretokenized_ids(
        valid, bos, max_new_tokens=4096, max_model_len=12288
    )
    assert checked == valid

    # Boundary exact fit: 8192 + 4096 == 12288 -> allowed.
    exact_fit = [bos] + [99] * 8191
    exact_out = bim.validate_pretokenized_ids(
        exact_fit, bos, max_new_tokens=4096, max_model_len=12288
    )
    assert len(exact_out) == 8192

    # 1 token over: 8193 + 4096 == 12289 > 12288 -> rejected.
    overflow = [bos] + [99] * 8192
    with pytest.raises(ValueError, match="overflow"):
        bim.validate_pretokenized_ids(overflow, bos, max_new_tokens=4096, max_model_len=12288)

    # Missing <bos>.
    with pytest.raises(ValueError, match="must start with bos_token_id"):
        bim.validate_pretokenized_ids([10, 20], bos)

    # Double <bos>.
    with pytest.raises(ValueError, match="Double <bos>"):
        bim.validate_pretokenized_ids([bos, bos, 20], bos)


def test_pretokenize_tasks_uses_add_special_tokens_false_and_enforces_bounds() -> None:
    class _FakeTokenizer:
        bos_token_id = 2
        eos_token_id = 1

        def __init__(self, tok_len: int) -> None:
            self.tok_len = tok_len
            self.calls: list[bool] = []

        def convert_tokens_to_ids(self, tok: str) -> int:
            return 106 if tok == "<turn|>" else -1

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            self.calls.append(add_special_tokens)
            assert text.startswith("<bos><|turn>user\n")
            return [2] + [42] * (self.tok_len - 1)

    templates = {
        "preamble": bim.PREAMBLE,
        "cell_templates": {"t0": {"source_genes": "TP53 MYC", "baseline_genes": "TP53 MYC"}},
        "kg_sentences": {},
    }
    task = {
        "task_id": "t_ok",
        "modality": "small_molecule",
        "drug_name": "Imatinib",
        "smiles": "CCO",
        "concentration_um": 0.5,
        "template_key": "t0",
        "max_new_tokens": 4096,
        "prompt_sha256": "",
    }
    prompt = bim.reconstruct_turn_prompt(task, templates, verify_sha256=False)
    task["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    tok_ok = _FakeTokenizer(tok_len=2500)
    ids_list, info = bim._pretokenize_tasks([task], templates, tok_ok, max_model_len=12288)
    assert tok_ok.calls == [False]
    assert len(ids_list[0]) == 2500
    assert info["stop_token_ids"] == [1, 106]
    assert info["max_prompt_tokens"] == 2500

    tok_overflow = _FakeTokenizer(tok_len=9000)
    with pytest.raises(ValueError, match="overflow"):
        bim._pretokenize_tasks([task], templates, tok_overflow, max_model_len=12288)


# ---------------------------------------------------------------------------
# 4. 11 + 13 = 24 shards without splitting perturbations
# ---------------------------------------------------------------------------


def test_sharding_11_plus_13_never_splits_perturbation_repeats() -> None:
    tahoe_perts = [
        {
            "pid": f"drug_{i:04d}",
            "name": f"D{i}",
            "b": "tahoe_native",
            "smiles": "CCO",
            "repeats": [[r, r, r + 1, f"{i:032x}{r:032x}"] for r in range(5)],
        }
        for i in range(2763)
    ]
    k562_perts = [
        {
            "pid": f"drug_{i:04d}",
            "name": f"D{i}",
            "b": "tahoe_renorm",
            "smiles": "CCO",
            "repeats": [[r, r, r + 1, f"{i:032x}{r:032x}"] for r in range(5)],
        }
        for i in range(2763)
    ] + [
        {
            "pid": f"crispr_G{i:03d}",
            "name": f"G{i:03d}",
            "b": "k562_crispr",
            "repeats": [[r, r, r + 1, f"{i:032x}{r:032x}"] for r in range(5)],
        }
        for i in range(428)
    ]

    t_shards = bim.partition_perturbations_into_shards(tahoe_perts, bim.DEFAULT_TAHOE_SHARDS)
    k_shards = bim.partition_perturbations_into_shards(k562_perts, bim.DEFAULT_K562_SHARDS)

    assert len(t_shards) == 11
    assert len(k_shards) == 13
    assert len(t_shards) + len(k_shards) == 24
    assert sum(len(s) for s in t_shards) == 2763
    assert sum(len(s) for s in k_shards) == 3191

    # Verify every perturbation's 5 repeats remain strictly in a single shard.
    seen_tahoe: set[str] = set()
    for shard in t_shards:
        pids_in_shard = [p["pid"] for p in shard]
        assert len(pids_in_shard) == len(set(pids_in_shard))
        assert seen_tahoe.isdisjoint(pids_in_shard)
        seen_tahoe.update(pids_in_shard)
        assert all(len(p["repeats"]) == 5 for p in shard)
    assert len(seen_tahoe) == 2763

    # Deterministic seed check.
    s1 = bim.compute_task_seed("tahoe_solid", "drug_ABC", 2)
    s2 = bim.compute_task_seed("tahoe_solid", "drug_ABC", 2)
    s3 = bim.compute_task_seed("tahoe_solid", "drug_ABC", 3)
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 < (2**31 - 1)


# ---------------------------------------------------------------------------
# 5. Shard execution: resume=True, single-task fallback, circuit breaker (>1%)
# ---------------------------------------------------------------------------


def _make_dummy_tasks(
    n_perts: int,
    n_repeats: int = 5,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    tasks: list[dict[str, Any]] = []
    ids: list[list[int]] = []
    for p in range(n_perts):
        for r in range(n_repeats):
            sha = hashlib.sha256(f"p{p}|r{r}".encode()).hexdigest()
            tasks.append(
                {
                    "task_id": f"tahoe_solid|drug_{p}|r{r}",
                    "context_id": "tahoe_solid",
                    "branch": "tahoe_native",
                    "decoder_name": "tahoe",
                    "perturbation_id": f"drug_{p}",
                    "name": f"Drug{p}",
                    "modality": "small_molecule",
                    "repeat_idx": r,
                    "cell_idx": r,
                    "seed": bim.compute_task_seed("tahoe_solid", f"drug_{p}", r),
                    "max_new_tokens": 4096,
                    "prompt_sha256": sha,
                }
            )
            ids.append([2, 10, 20, 30])
    return tasks, ids


def test_execute_shard_resume_and_single_task_fallback(tmp_path: Path) -> None:
    tasks, ids = _make_dummy_tasks(n_perts=4, n_repeats=5)  # 20 tasks
    out_jsonl = tmp_path / "shard_000.jsonl"
    skip_jsonl = tmp_path / "shard_000_skipped.jsonl"

    # Pre-seed first 5 tasks (pert 0) as already completed.
    pre_records = [
        bim._build_s2b_record(
            t,
            prompt_token_count=4,
            raw_text="+TP53 -MYC",
            generated_token_count=2,
            finish_reason="eos_or_eot",
            latency_sec=0.01,
            gpu_name="L40S",
            error=None,
        )
        for t in tasks[:5]
    ]
    bim.append_jsonl_records(out_jsonl, pre_records)

    fail_sha = tasks[7]["prompt_sha256"]
    commits: list[int] = []

    def _gen(c_tasks: Any, _c_ids: Any) -> list[tuple[str, int, str]]:
        if any(t["prompt_sha256"] == fail_sha for t in c_tasks):
            raise RuntimeError("Synthetic CUDA failure on single prompt")
        return [("+TP53 -MYC", 2, "stop") for _ in c_tasks]

    res = bim.execute_shard_with_engine(
        tasks,
        input_ids_by_task=ids,
        output_jsonl=out_jsonl,
        skipped_jsonl=skip_jsonl,
        generate_batch_fn=_gen,
        checkpoint_perts=2,
        chunk_tasks=5,
        resume=True,
        commit_fn=lambda: commits.append(1),
        circuit_breaker_min_tasks=50,
    )

    assert res["skipped_resumed"] == 5
    assert res["completed_this_run"] == 14
    assert res["errors_this_run"] == 1
    assert len(commits) == 2  # 3 remaining perts chunked by checkpoint_perts=2 -> 2 commits

    skipped_lines = bim._load_jsonl(skip_jsonl)
    assert len(skipped_lines) == 1
    assert skipped_lines[0]["prompt_sha256"] == fail_sha
    assert "Synthetic CUDA failure" in skipped_lines[0]["error"]


def test_execute_shard_circuit_breaker_aborts_on_error_and_malformed_rates(tmp_path: Path) -> None:
    # Case A: error_rate > 1% after >= 50 tasks triggers commit + BatchQualityAbortError.
    tasks, ids = _make_dummy_tasks(n_perts=12, n_repeats=5)  # 60 tasks
    fail_shas = {tasks[0]["prompt_sha256"], tasks[1]["prompt_sha256"]}  # 2/50 = 4% > 1%
    commits_a: list[int] = []

    def _gen_err(c_tasks: Any, _c_ids: Any) -> list[tuple[str, int, str]]:
        if any(t["prompt_sha256"] in fail_shas for t in c_tasks):
            raise RuntimeError("Boom")
        return [("+TP53 -MYC", 2, "stop") for _ in c_tasks]

    with pytest.raises(bim.BatchQualityAbortError, match="error_rate"):
        bim.execute_shard_with_engine(
            tasks,
            input_ids_by_task=ids,
            output_jsonl=tmp_path / "err_out.jsonl",
            skipped_jsonl=tmp_path / "err_skip.jsonl",
            generate_batch_fn=_gen_err,
            checkpoint_perts=10,  # 50 tasks on first commit -> trips immediately
            commit_fn=lambda: commits_a.append(1),
        )
    assert len(commits_a) == 1

    # Case B: malformed_token_rate > 1% in head-500 triggers commit + BatchQualityAbortError.
    commits_b: list[int] = []

    def _gen_malformed(c_tasks: Any, _c_ids: Any) -> list[tuple[str, int, str]]:
        return [("+TP53 invalid_word garbage_token -MYC", 4, "stop") for _ in c_tasks]

    with pytest.raises(bim.BatchQualityAbortError, match="head500_malformed_token_rate"):
        bim.execute_shard_with_engine(
            tasks,
            input_ids_by_task=ids,
            output_jsonl=tmp_path / "mal_out.jsonl",
            skipped_jsonl=tmp_path / "mal_skip.jsonl",
            generate_batch_fn=_gen_malformed,
            checkpoint_perts=10,
            commit_fn=lambda: commits_b.append(1),
        )
    assert len(commits_b) == 1


def test_execute_shard_circuit_breaker_head500_vs_late_tail_loop(tmp_path: Path) -> None:
    """Option A: strict <=1% head-500 + <=8% full cap tolerates rare late-tail loops."""
    tasks, ids = _make_dummy_tasks(n_perts=10, n_repeats=5)  # 50 tasks
    clean_head = " ".join(["+TP53", "-MYC"] * 300)  # 600 valid tokens
    # 600 valid head tokens + 300 malformed tail tokens (~33% on this single seq)
    # On 5/50 seqs -> 1500 / (50*600 + 5*300) = 4.76% full malformed (<= 8%), 0% head500!
    late_loop_text = clean_head + " " + " ".join(["+", "rats"] * 150)
    loop_shas = {tasks[i]["prompt_sha256"] for i in range(5)}

    def _gen_mild_tail(c_tasks: Any, _c_ids: Any) -> list[tuple[str, int, str]]:
        return [
            (late_loop_text if t["prompt_sha256"] in loop_shas else clean_head, 1000, "length")
            for t in c_tasks
        ]

    res = bim.execute_shard_with_engine(
        tasks,
        input_ids_by_task=ids,
        output_jsonl=tmp_path / "mild_out.jsonl",
        skipped_jsonl=tmp_path / "mild_skip.jsonl",
        generate_batch_fn=_gen_mild_tail,
        checkpoint_perts=10,
    )
    assert res["completed_this_run"] == 50
    assert res["head500_malformed_token_rate"] == 0.0
    assert 0.01 < res["malformed_token_rate"] <= 0.08
    assert res["n_late_tail_loop_seqs"] == 5

    # Severe full-sequence collapse (> 8% even with clean head500) MUST still abort.
    severe_loop_text = clean_head + " " + " ".join(["+", "rats"] * 200)
    with pytest.raises(bim.BatchQualityAbortError, match="malformed_token_rate="):
        bim.execute_shard_with_engine(
            tasks,
            input_ids_by_task=ids,
            output_jsonl=tmp_path / "sev_out.jsonl",
            skipped_jsonl=tmp_path / "sev_skip.jsonl",
            generate_batch_fn=lambda c_t, _c_i: [(severe_loop_text, 1000, "length") for _ in c_t],
            checkpoint_perts=10,
        )


# ---------------------------------------------------------------------------
# 6. Stage 2 clamp (-1.455e-11) + native-before-shared projection order
# ---------------------------------------------------------------------------


def test_reconstruct_perturbation_stage2_clamp_and_shared_projection_order() -> None:
    native_genes = ["ONLY_TAHOE", "SHARED_A", "SHARED_B", "SHARED_C"]
    context_genes = ["SHARED_A", "SHARED_B", "SHARED_C"]
    proj_idx = np.array([1, 2, 3], dtype=np.int64)

    ctrl = np.array([0.5, 0.25, 0.0, 1.0], dtype=np.float32)
    baseline = np.array([0.5, 0.25, 0.0, 1.0], dtype=np.float32)

    recorded_calls: list[tuple[list[str], list[str], int]] = []

    class _SpyDecoder:
        def reconstruct(
            self,
            stage1_output: tuple[list[str], list[str]],
            genes: list[str],
            ctrl_expr: np.ndarray,
            base_expr: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            up, down = stage1_output
            recorded_calls.append((list(up), list(down), len(genes)))
            # Simulate -1.455e-11 float32 ULP underflow on SHARED_B (index 2).
            pred = np.array([0.6, 0.75, -1.455e-11, 0.4], dtype=np.float32)
            return pred, pred - ctrl_expr

    rec = {
        "cell_idx": 0,
        "raw_text": "+ONLY_TAHOE +SHARED_A +SHARED_A -SHARED_C +SHARED_C",
        "error": None,
    }
    out = bim.reconstruct_perturbation_vectors(
        [rec],
        native_genes=native_genes,
        context_genes=context_genes,
        native_to_context_indices=proj_idx,
        decoder=_SpyDecoder(),
        ctrl_by_cell={0: ctrl},
        baseline_by_cell={0: baseline},
    )

    # 1. Stage 2 MUST receive full deduplicated native lists & native vocab length (4).
    assert recorded_calls == [(["ONLY_TAHOE", "SHARED_A"], ["SHARED_C"], 4)]

    # 2. Defensive clamp on -1.455e-11 -> pred_expr[2] == 0.0 -> lfc[2] == 0.0 - 0.0 == 0.0 (>= 0).
    assert out["stage2_lfc_f16"].dtype == np.float16
    assert out["stage2_lfc_f16"].shape == (3,)
    assert float(out["stage2_lfc_f16"][1]) == 0.0  # clamped, not negative -1.455e-11
    assert np.isclose(float(out["stage2_lfc_f16"][0]), 0.5, atol=1e-3)
    assert np.isclose(float(out["stage2_lfc_f16"][2]), -0.6, atol=1e-3)

    # 3. Stage 1 MUST filter to shared_18127 BEFORE ranking: SHARED_A becomes rank 1 -> +1.0!
    col_to_val = {
        int(c): float(v)
        for c, v in zip(out["stage1_cols"], out["stage1_vals"], strict=True)
    }
    assert math.isclose(col_to_val[0], 1.0 / math.log2(2), rel_tol=1e-6)  # SHARED_A rank 1
    assert math.isclose(col_to_val[2], -1.0 / math.log2(2), rel_tol=1e-6)  # SHARED_C rank 1


# ---------------------------------------------------------------------------
# 7. Pilot fidelity selector & exact cost projection
# ---------------------------------------------------------------------------


def test_evaluate_pilot_configs_selects_fastest_passing_and_projects_cost(tmp_path: Path) -> None:
    pilot_dir = tmp_path / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    vocab = ["TP53", "MYC", "EGFR", "CDKN1A", "ABL1", "BCR"]
    templates = {"gene_vocabs": {"tahoe": " ".join(vocab), "k562": " ".join(vocab)}}

    def _write_pilot_jsonl(name: str, raw_text: str, gen_tokens: int) -> None:
        recs = []
        for idx in range(5):
            recs.append(
                {
                    "context_id": "tahoe_solid",
                    "branch": "tahoe_native",
                    "perturbation_id": "drug_A",
                    "repeat_idx": idx,
                    "generated_token_count": gen_tokens,
                    "raw_text": raw_text,
                    "error": None,
                }
            )
        bim.append_jsonl_records(pilot_dir / f"{name}.jsonl", recs)

    _write_pilot_jsonl("baseline_c32", "+TP53 +EGFR -MYC -CDKN1A", 2000)
    _write_pilot_jsonl("opt_s128_noprefix", "+TP53 +EGFR -MYC -CDKN1A", 2050)
    # Faster config that flips signs -> w_bar_pearson = -1.0 < 0.80 -> MUST BE REJECTED!
    _write_pilot_jsonl("opt_s192_noprefix", "-TP53 -EGFR +MYC +CDKN1A", 2000)

    metrics = {
        "baseline_c32": {
            "status": "ok",
            "tokens_per_s": 800.0,
            "perturbations_per_min": 8.0,
            "model_load_time_s": 120.0,
            "generation_wall_time_s": 100.0,
            "max_prompt_tokens": 2500,
            "n_errors": 0,
            "vllm_config": {"max_num_seqs": 32},
        },
        "opt_s128_noprefix": {
            "status": "ok",
            "tokens_per_s": 1600.0,
            "perturbations_per_min": 16.0,
            "model_load_time_s": 120.0,
            "generation_wall_time_s": 50.0,
            "max_prompt_tokens": 2500,
            "n_errors": 0,
            "vllm_config": {"max_num_seqs": 128},
        },
        "opt_s192_noprefix": {
            "status": "ok",
            "tokens_per_s": 2200.0,
            "perturbations_per_min": 22.0,
            "model_load_time_s": 120.0,
            "generation_wall_time_s": 36.0,
            "max_prompt_tokens": 2500,
            "n_errors": 0,
            "vllm_config": {"max_num_seqs": 192},
        },
        "opt_s128_prefix": {
            "status": "failed",
            "error": "CUDA OOM",
            "vllm_config": {"max_num_seqs": 128, "enable_prefix_caching": 1},
        },
    }

    summary = bim.evaluate_pilot_configs(
        pilot_dir,
        metrics,
        templates,
        total_tasks_by_branch={"tahoe_native": 13815, "tahoe_renorm": 13815, "k562_crispr": 2140},
        gpu="L40S",
        max_workers=8,
    )

    assert summary["winner_config_name"] == "opt_s128_noprefix"
    assert summary["configs"]["opt_s192_noprefix"]["passes_fidelity_gate"] is False
    assert summary["configs"]["opt_s128_prefix"]["passes_fidelity_gate"] is False
    proj = summary["projection"]
    assert proj is not None
    assert proj["total_tasks"] == 29770
    assert math.isclose(proj["cold_start_gpu_hours"], (8 * 120.0) / 3600.0, rel_tol=1e-6)
    assert math.isclose(proj["gross_usd"], proj["total_gpu_hours"] * 1.95, rel_tol=1e-6)
    assert math.isclose(
        proj["net_usd_after_starter"], max(0.0, proj["gross_usd"] - 30.0), rel_tol=1e-6
    )


# ---------------------------------------------------------------------------
# 8. End-to-end mini CPU pipeline (plan -> build-cpu -> verify Zero-psutil)
#    + 9. Mocked publish_to_hf_datasets
# ---------------------------------------------------------------------------


def test_end_to_end_cpu_plan_build_verify_and_mocked_publish(tmp_path: Path) -> None:
    paths = _make_mini_artifacts_and_catalogs(tmp_path)
    work_dir = tmp_path / "work"
    indices_root = tmp_path / "indices" / "v0.1"

    # Stage 1: plan
    plan = bim.plan_s2b_manifests(
        catalog_dir=paths["catalog_dir"],
        work_dir=work_dir,
        artifacts_dir=paths["artifacts_dir"],
        tahoe_shards=3,
        k562_shards=4,
        n_repeats=2,
    )
    assert plan["k562_ordinal_invariance_passed"] == 2
    assert plan["total_manifest_bytes"] < bim.MAX_MANIFEST_BYTES
    assert plan["n_pilot_tasks"] == 20 * 2  # 20 pilot perts x 2 repeats
    assert plan["shard_counts"] == {"tahoe_solid": 3, "k562_aligned": 4}

    # Synthesize shard JSONL outputs directly from planned manifests.
    rng = np.random.default_rng(99)
    templates = json.loads((work_dir / "manifests" / "templates.json").read_text("utf-8"))
    vocabs = bim.get_template_gene_vocabs(templates)

    for ctx_id in ("tahoe_solid", "k562_aligned"):
        for shard_file in sorted((work_dir / "manifests" / ctx_id).glob("shard_*.json")):
            manifest = json.loads(shard_file.read_text("utf-8"))
            tasks = bim.expand_shard_tasks(manifest)
            recs = []
            for task in tasks:
                bim.reconstruct_turn_prompt(task, templates, verify_sha256=True)
                g_pool = vocabs["tahoe"] if task["decoder_name"] == "tahoe" else vocabs["k562"]
                chosen = rng.choice(g_pool, size=10, replace=False).tolist()
                up_s = " ".join(f"+{g}" for g in chosen[:5])
                dn_s = " ".join(f"-{g}" for g in chosen[5:])
                raw = f"{up_s} {dn_s}"
                recs.append(
                    bim._build_s2b_record(
                        task,
                        prompt_token_count=128,
                        raw_text=raw,
                        generated_token_count=10,
                        finish_reason="eos_or_eot",
                        latency_sec=0.01,
                        gpu_name="L40S",
                        error=None,
                    )
                )
            out_path = work_dir / "shards" / ctx_id / (shard_file.stem + ".jsonl")
            bim.append_jsonl_records(out_path, recs)

    # Stage 5: build-cpu (including build_null_distributions_for_context!)
    built = bim.build_all_indices_cpu(
        catalog_dir=paths["catalog_dir"],
        shards_dir=work_dir / "shards",
        indices_root=indices_root,
        artifacts_dir=paths["artifacts_dir"],
        n_repeats=2,
    )
    assert set(built["contexts"].keys()) == {"tahoe_solid", "k562_aligned"}

    # Verify exact 25-column metadata.parquet schema.
    for ctx_id in ("tahoe_solid", "k562_aligned"):
        tbl = pq.read_table(indices_root / ctx_id / "metadata.parquet")
        assert len(tbl.column_names) == 25
        assert tbl.schema.equals(bim.get_metadata_parquet_schema(), check_metadata=False)

    # Stage 6: verify (Zero-psutil!)
    verify_out = tmp_path / "benchmarks" / "s2b_index_build_summary.json"
    ver = bim.verify_all_indices(
        indices_root,
        summary_output=verify_out,
        work_dir=work_dir,
        check_positive_controls=False,
    )
    assert ver["all_passed"] is True
    assert verify_out.is_file()
    for ctx_id in ("tahoe_solid", "k562_aligned"):
        c_rep = ver["contexts"][ctx_id]
        assert c_rep["cold_load_pass"] is True
        assert c_rep["ram_budget_pass"] is True
        assert c_rep["sha256_mismatches"] == []
        assert c_rep["errors"] == []
        assert c_rep["rss_after_mb"] > 0.0
    assert ver["contexts"]["k562_aligned"]["validated_match_result_modalities"] == [
        "crispr_knockdown",
        "small_molecule",
    ]

    # Stage 7: mocked publish_to_hf_datasets
    calls: list[tuple[str, dict[str, Any]]] = []
    uploaded_readme: list[str] = []

    class _MockHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            calls.append(("create_repo", kwargs))

        def upload_folder(self, **kwargs: Any) -> None:
            calls.append(("upload_folder", kwargs))

        def upload_file(self, **kwargs: Any) -> None:
            calls.append(("upload_file", kwargs))
            uploaded_readme.append(Path(kwargs["path_or_fileobj"]).read_text("utf-8"))

        def create_tag(self, **kwargs: Any) -> None:
            calls.append(("create_tag", kwargs))

    def _mock_download(
        *,
        repo_id: str,
        repo_type: str,
        revision: str,
        filename: str,
        local_dir: str,
        token: str | None = None,
    ) -> str:
        assert repo_type == "dataset"
        assert revision == "v0.1"
        rel = filename.removeprefix("v0.1/")
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(indices_root / rel, dest)
        return str(dest)

    pub = bim.publish_to_hf_datasets(
        indices_root,
        repo_id="phenocel/phenocel-indices",
        index_version="v0.1",
        token="hf_dummy_token",
        check_positive_controls=False,
        api=_MockHfApi(),
        download_fn=_mock_download,
    )
    assert [c[0] for c in calls] == ["create_repo", "upload_folder", "upload_file", "create_tag"]
    assert pub["repo_id"] == "phenocel/phenocel-indices"
    assert "license: apache-2.0" in uploaded_readme[0]
    assert "Research-Use-Only" in uploaded_readme[0]
    assert set(pub["verified_downloads"].keys()) == {"tahoe_solid", "k562_aligned"}

    with pytest.raises(ValueError, match="--repo-id"):
        bim.publish_to_hf_datasets(indices_root, repo_id="invalid_no_slash", api=_MockHfApi())


# ---------------------------------------------------------------------------
# 10. AST + Runtime Hygiene & Modal 1.7.0 Contract Guard
# ---------------------------------------------------------------------------


def test_build_index_modal_ast_and_runtime_hygiene() -> None:
    src_path = SCRIPTS_DIR / "build_index_modal.py"
    raw_bytes = src_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "build_index_modal.py must use strict LF line endings"

    tree = ast.parse(raw_bytes.decode("utf-8"))

    # CRITICAL modal==1.7.0 rule: NO `from __future__ import annotations`!
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            names = [alias.name for alias in node.names]
            assert "annotations" not in names, (
                "from __future__ import annotations breaks modal==1.7.0 modal.parameter()"
            )

    # Zero unconditional top-level forbidden imports.
    forbidden_top = {
        "torch",
        "transformers",
        "modal",
        "rdkit",
        "pandas",
        "psutil",
        "pyarrow",
        "scipy",
        "huggingface_hub",
        "phenocel",
    }
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                root = alias.name.split(".")[0]
                assert root not in forbidden_top, f"Forbidden top-level import: {alias.name}"
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            root = stmt.module.split(".")[0]
            assert root not in forbidden_top, f"Forbidden top-level from-import: {stmt.module}"

    # Verify VLLMBatchWorker modal.parameter() annotations never use float.
    found_worker = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "VLLMBatchWorker":
            found_worker = True
            for item in node.body:
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.value, ast.Call)
                    and isinstance(item.value.func, ast.Attribute)
                    and item.value.func.attr == "parameter"
                ):
                    ann_src = ast.unparse(item.annotation)
                    assert ann_src in {"int", "str", "bytes", "bool"}, (
                        f"modal==1.7.0 modal.parameter() forbids {ann_src!r} "
                        f"on {ast.unparse(item.target)}"
                    )
    assert found_worker, "VLLMBatchWorker class definition not found"

    # Runtime Zero-PyTorch / Zero-psutil / Zero-pandas check.
    for forbidden_mod in ("torch", "transformers", "psutil", "pandas", "rdkit"):
        assert forbidden_mod not in sys.modules

    # Default indices root must live inside .cache/ to keep git status clean.
    assert bim.DEFAULT_INDICES_ROOT.as_posix() == ".cache/indices/v0.1"


def test_execute_shard_groups_perturbations_by_context_and_id(tmp_path: Path) -> None:
    """Identical perturbation_ids across different contexts must not be merged."""
    tasks: list[dict[str, Any]] = []
    ids: list[list[int]] = []
    for ctx_id in ("tahoe_solid", "k562_aligned"):
        sha = hashlib.sha256(f"{ctx_id}|drug_0|r0".encode()).hexdigest()
        tasks.append(
            {
                "task_id": f"{ctx_id}|drug_0|r0",
                "context_id": ctx_id,
                "branch": "tahoe_native" if ctx_id == "tahoe_solid" else "tahoe_renorm",
                "decoder_name": "tahoe",
                "perturbation_id": "drug_0",
                "name": "Drug0",
                "modality": "small_molecule",
                "repeat_idx": 0,
                "cell_idx": 0,
                "seed": bim.compute_task_seed(ctx_id, "drug_0", 0),
                "max_new_tokens": 4096,
                "prompt_sha256": sha,
            }
        )
        ids.append([2, 10, 20, 30])

    commits: list[int] = []
    res = bim.execute_shard_with_engine(
        tasks,
        input_ids_by_task=ids,
        output_jsonl=tmp_path / "ctx_split.jsonl",
        skipped_jsonl=tmp_path / "ctx_split_skipped.jsonl",
        generate_batch_fn=lambda c_t, _c_i: [("+TP53 -MYC", 2, "stop") for _ in c_t],
        checkpoint_perts=1,
        chunk_tasks=5,
        resume=False,
        commit_fn=lambda: commits.append(1),
        circuit_breaker_min_tasks=50,
    )
    assert res["completed_this_run"] == 2
    # 1 initial commit on resume=False cleanup + 2 separate 1-pert commits (not merged into 1).
    assert len(commits) == 3
