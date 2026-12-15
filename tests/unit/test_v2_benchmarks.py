"""Unit and scientific-contract tests for PhenoCel v0.2 benchmark suite & results_v0.2.json.

CI Contract (Ajuste #4):
- ALL schema, integrity, scientific-contract, licensing, Tara, MCP security, and
  cross-artifact parity tests on ``benchmarks/results_v0.2.json`` MUST execute with
  ZERO skips in CI (even without ``.cache/packs/v0.2/``, ``rdkit``, or ``h5py``).
- Only live-pack execution tests touching ``.cache/packs/v0.2/`` may use ``pytest.mark.skipif``.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
RESULTS_V02_PATH = BENCHMARKS_DIR / "results_v0.2.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_v2_benchmarks.py"
LIVE_TAHOE_DIR = REPO_ROOT / ".cache" / "packs" / "v0.2" / "tahoe_100m_full" / "0.2.0"

FORBIDDEN_TOP_LEVEL_IMPORTS: frozenset[str] = frozenset(
    {"rdkit", "h5py", "torch", "transformers", "duckdb", "pandas", "scanpy", "anndata"}
)


def _load_json(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert isinstance(data, dict)
    return data


def _assert_all_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_all_finite(item, f"{path}[{idx}]")


@pytest.fixture(scope="module")
def results_v02() -> dict[str, Any]:
    return _load_json(RESULTS_V02_PATH)


@pytest.fixture(scope="module")
def v2_gate_f() -> dict[str, Any]:
    return _load_json(BENCHMARKS_DIR / "v2_gate_f.json")


@pytest.fixture(scope="module")
def v2_gate_b3() -> dict[str, Any]:
    return _load_json(BENCHMARKS_DIR / "v2_gate_b3.json")


@pytest.fixture(scope="module")
def v2_gates_b_c() -> dict[str, Any]:
    return _load_json(BENCHMARKS_DIR / "v2_gates_b_c.json")


@pytest.fixture(scope="module")
def v2_gates_a_d_e() -> dict[str, Any]:
    return _load_json(BENCHMARKS_DIR / "v2_gates_a_d_e.json")


@pytest.fixture(scope="module")
def s3b_gate5() -> dict[str, Any]:
    return _load_json(BENCHMARKS_DIR / "s3b_gate5_quantization.json")


# ---------------------------------------------------------------------------
# 1. Script Static Hygiene (Zero-Skip in CI)
# ---------------------------------------------------------------------------


def test_script_has_zero_top_level_forbidden_imports() -> None:
    """scripts/run_v2_benchmarks.py must not import rdkit/h5py/torch/duckdb/pandas at top level."""
    assert SCRIPT_PATH.is_file()
    source = SCRIPT_PATH.read_bytes()
    assert b"\r\n" not in source, "scripts/run_v2_benchmarks.py must use pure LF line endings"
    tree = ast.parse(source.decode("utf-8"))
    top_level_roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_roots.add(node.module.split(".", 1)[0])
    leaked = top_level_roots & FORBIDDEN_TOP_LEVEL_IMPORTS
    assert not leaked, f"Forbidden top-level imports in run_v2_benchmarks.py: {sorted(leaked)}"


# ---------------------------------------------------------------------------
# 2. Artifact Integrity, Portability & Prohibitions (Zero-Skip in CI)
# ---------------------------------------------------------------------------


def test_results_v02_exists_valid_lf_json_zero_nan_inf(results_v02: dict[str, Any]) -> None:
    assert RESULTS_V02_PATH.is_file()
    raw_bytes = RESULTS_V02_PATH.read_bytes()
    assert b"\r\n" not in raw_bytes, "benchmarks/results_v0.2.json must use pure LF line endings"
    _assert_all_finite(results_v02)
    assert results_v02["schema_version"] == "0.2.0"
    assert results_v02["offline_mode"] is True
    assert results_v02["global_absolute_expression_pearson_prohibited"] is True


def test_results_v02_zero_host_paths_or_usernames() -> None:
    raw_text = RESULTS_V02_PATH.read_text(encoding="utf-8")
    lower = raw_text.lower()
    home_name = Path.home().name.lower()
    forbidden_tokens: list[str] = ["c:\\", "c:/", "/users/", "/home/"]
    if len(home_name) >= 3:
        forbidden_tokens.append(home_name)
    for forbidden in forbidden_tokens:
        assert forbidden not in lower, f"Host path or username leaked into JSON: {forbidden!r}"


def test_results_v02_all_5_blocks_present(results_v02: dict[str, Any]) -> None:
    expected_blocks = {
        "benchmark1_ablation_moa_and_scaffold_hopping",
        "benchmark2_mode_a_replogle_to_tahoe",
        "benchmark3_mode_b_disease_reversal",
        "benchmark4_reliability_viability_tara_and_agentic",
        "benchmark5_layer3_cellgemma_capabilities_and_limits",
    }
    assert expected_blocks.issubset(results_v02.keys())


# ---------------------------------------------------------------------------
# 3. Block 1 — Ajuste #1 Strict Labeling, Scaffold-Hopping & ECFP4 (Zero-Skip)
# ---------------------------------------------------------------------------


def test_block1_ajuste1_strict_labeling_and_ablations(
    results_v02: dict[str, Any],
    v2_gate_f: dict[str, Any],
    v2_gates_a_d_e: dict[str, Any],
) -> None:
    b1 = results_v02["benchmark1_ablation_moa_and_scaffold_hopping"]
    live = b1["live_pack_v0_2"]
    assert live["source"] == "live_pack_v0.2"
    assert live["n_compounds_per_dose"] == 379
    assert live["parity_audit"]["batched_vs_pack_scorer_v2_max_abs_diff"] < 1e-10

    expected_methods = {
        "wxsum_multiline_consensus",
        "wxcos_multiline_consensus",
        "xsum_binary_multiline",
        "wxsum_pan_genome",
        "pathway_ulm_offline",
        "naive_full_cosine_uncalibrated",
        "ecfp4_tanimoto_2d_baseline",
    }
    for dose_lbl in ("0.05uM", "0.5uM", "5.0uM"):
        d_blk = live["per_dose"][dose_lbl]
        for mode_k in ("exact_moa_ge2_standard", "exact_moa_ge2_scaffold_hopping"):
            m_map = d_blk[mode_k]
            assert set(m_map.keys()) == expected_methods
            assert "raw_lfc" not in m_map, (
                "Ajuste #1: live pack cosine must NEVER be labeled raw_lfc"
            )
            assert m_map["wxsum_multiline_consensus"]["n_classes"] == 31
            assert m_map["wxsum_multiline_consensus"]["n_queries"] in (322, 323)
            for metrics in m_map.values():
                assert 0.0 <= metrics["macro_auroc"] <= 1.0
                assert 0.0 <= metrics["micro_auroc"] <= 1.0
                assert 0.0 <= metrics["macro_recall_at_10"] <= 1.0
                assert 0.0 <= metrics["macro_mrr"] <= 1.0

    # Scaffold collapse redundancy must eliminate 100% of duplicate scaffolds
    sc_red = live["scaffold_collapse_redundancy_5uM"]
    assert (
        sc_red["pack_scorer_v2_30_query_audit"]["top10_duplicate_scaffold_rate_collapse_scaffold"]
        == 0.0
    )
    assert (
        sc_red["all_323_moa_queries_wxsum_multiline_consensus"][
            "top10_duplicate_scaffold_rate_collapse_scaffold"
        ]
        == 0.0
    )

    # Consolidated blocks strictly separated with explicit provenance & Gate F/E parity
    cons = b1["consolidated_ablations"]
    raw_vs_cr = cons["raw_lfc_vs_col_then_row_zscore"]
    assert raw_vs_cr["source"] == "consolidated_v2_gate_f"
    assert raw_vs_cr["pdex_finite_lfc_mad_vs_basal_spearman"] == pytest.approx(
        v2_gate_f["basal_heteroscedasticity_audit"]["pdex_finite_lfc_mad_vs_basal_spearman"],
        abs=1e-9,
    )
    assert raw_vs_cr["pdex_vs_pydeseq2_median_delta_spearman"] == pytest.approx(
        v2_gate_f["decisions"]["F1_etl_source"]["median_delta_spearman"], abs=1e-9
    )

    ce2k = cons["cell_eval_2k_hvg"]
    assert ce2k["source"] == "consolidated_v2_gates_a_d_e"
    assert ce2k["delta_mad_vs_dmso_basal_spearman"] == pytest.approx(
        v2_gates_a_d_e["gate_e_experimental_first_pilot"][
            "adjustment1_scale_sensitivity_vs_dmso_basal"
        ]["correlations_with_dmso_mean_expr"]["delta_mad"]["spearman"],
        abs=1e-9,
    )
    assert ce2k["szalai_10_present_2k_hvg"] == 1
    assert ce2k["szalai_10_present_full_genome"] == 10
    assert b1["v0_1_0_migration_note"]["role"] == "historical_migration_note_not_primary_rival"


# ---------------------------------------------------------------------------
# 4. Block 2 — Mode A Replogle -> Tahoe & SigCom LINCS Parity (Zero-Skip)
# ---------------------------------------------------------------------------


def test_block2_mode_a_positive_controls_and_sigcom_lincs(
    results_v02: dict[str, Any],
    v2_gate_f: dict[str, Any],
) -> None:
    b2 = results_v02["benchmark2_mode_a_replogle_to_tahoe"]
    live = b2["live_pack_v0_2"]
    assert live["source"] == "live_pack_v0.2"
    assert set(live["per_query_pack"].keys()) == {"replogle_k562", "replogle_rpe1"}

    # Clean live positive controls
    ctrls = live["biological_positive_controls_k562_to_tahoe"]
    mtor5 = ctrls["MTOR_5.0uM_multiline"]
    assert mtor5["confidence_status"] == "high"
    assert mtor5["canonical_positive_hits"][0]["rank"] == 1
    assert "Rapamycin" in mtor5["canonical_positive_hits"][0]["name"]
    assert mtor5["collapse_by_scaffold_top5"][0]["cluster_size"] >= 2

    xpo1_5 = ctrls["XPO1_5.0uM_multiline"]
    assert xpo1_5["canonical_positive_hits"][0]["rank"] == 1
    assert "Selinexor" in xpo1_5["canonical_positive_hits"][0]["name"]

    psmb5_005 = ctrls["PSMB5_0.05uM_pan"]
    assert psmb5_005["canonical_positive_hits"][0]["rank"] == 1
    assert "Bortezomib" in psmb5_005["canonical_positive_hits"][0]["name"]

    # Symmetric 1:1 SigCom LINCS disclosure matches v2_gate_f.json
    sym = b2["symmetric_vs_sigcom_lincs"]
    assert sym["source"] == "consolidated_v2_gate_f"
    assert sym["shared_universe_k_inchikey27"] == 225
    lincs_ref = v2_gate_f["experiment_e_mode_a_replogle"]["sigcom_lincs_mode_a_symmetric"]
    assert sym["sigcom_lincs"]["macro_auroc"] == pytest.approx(lincs_ref["macro_auroc"], abs=1e-9)
    assert sym["sigcom_lincs"]["mrr"] == pytest.approx(lincs_ref["mrr"], abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Block 3 — Mode B Zenodo-4 Polarity, TF ULM & CREEDS-7 (Zero-Skip)
# ---------------------------------------------------------------------------


def test_block3_mode_b_zenodo_polarity_tf_ulm_and_creeds(
    results_v02: dict[str, Any],
    v2_gate_f: dict[str, Any],
) -> None:
    b3 = results_v02["benchmark3_mode_b_disease_reversal"]
    zen = b3["drugreflector_zenodo_4"]
    assert zen["source"] == "live_pack_v0.2"
    pol = zen["polarity_verification"]
    assert pol["upstream_license"] == "CC-BY-4.0"
    for cid in (
        "zenodo_breast_er",
        "zenodo_breast_her2",
        "zenodo_breast_tn",
        "zenodo_ball_pro_b",
    ):
        assert pol["cohorts"][cid]["polarity_assertion_passed"] is True
        assert cid in zen["per_cohort"]

    tf_info = zen["tf_regulons_ccby4_info"]
    assert tf_info["license_tier"] == "commercial_safe"
    assert tf_info["upstream_license"] == "CC-BY-4.0"
    assert tf_info["n_tfs_active_on_tahoe"] >= 400
    assert "tf_regulons_ccby4_ulm" in zen["macro_4_cohorts_native_379"]

    creeds = b3["creeds_7_cohorts"]
    assert creeds["gene_coverage_comparison"]["tahoe_100m_full_creeds_solid_5_mean"] > 0.90
    assert creeds["gene_coverage_comparison"][
        "cell_eval_2k_hvg_creeds_solid_5_mean"
    ] == pytest.approx(0.2185, abs=1e-6)
    assert creeds["n_universe_native"] == 379
    assert creeds["n_universe_k_shared_inter_lincs"] == 225
    assert creeds["macro_solid_5_k_shared_225"] is not None

    lincs_ref = v2_gate_f["experiment_a_b_full_genome_scoring_consensus"][
        "macro_creeds_solid_5_k_shared_inter_lincs"
    ]["sigcom_lincs_full_zsum"]
    assert creeds["symmetric_sigcom_lincs_disclosure"]["solid_5_macro_auroc"] == pytest.approx(
        lincs_ref["auroc"], abs=1e-9
    )


# ---------------------------------------------------------------------------
# 6. Block 4 — 2-Column Viability, Abstention, Mode C, Tara & Agentic (Zero-Skip)
# ---------------------------------------------------------------------------


def test_block4_viability_two_column_strictly_separated(
    results_v02: dict[str, Any],
    v2_gate_f: dict[str, Any],
) -> None:
    b4 = results_v02["benchmark4_reliability_viability_tara_and_agentic"]
    viab = b4["viability_two_column_audit"]
    assert viab["never_blended"] is True

    col_a = viab["column_a_commercial_safe_default"]
    assert col_a["source"] == "live_pack_v0.2"
    assert col_a["license_tier"] == "commercial_safe"
    assert col_a["emeraldbay_pack_measured"] == 91
    assert col_a["tahoe_pack_measured_rows"] == 33
    assert col_a["tahoe_pack_not_measured_rows"] == 1104
    assert col_a["live_indication_policy_check"]["oncology_default_recall_drop"] == 0.0
    assert col_a["live_indication_policy_check"]["non_oncology_pan_cytotoxic_leaks_remaining"] == 0

    col_b = viab["column_b_academic_nc_opt_in"]
    assert col_b["source"] == "consolidated_v2_gate_f"
    assert col_b["license_tier"] == "academic_nc"
    gf_d = v2_gate_f["experiment_d_viability_and_abstention"]
    assert col_b["n_measured_union"] == gf_d["viability_coverage"]["n_measured_union"] == 270
    assert col_b["roc_auc_prism_pan_tox_predicts_pan_cytotoxic"] == pytest.approx(1.0, abs=1e-9)
    assert col_b["roc_auc_prism_driver_selectivity_predicts_tki"] == pytest.approx(1.0, abs=1e-9)
    assert col_b["non_oncology_top20_contamination_after"] == 0.0


def test_block4_abstention_mode_c_tara_and_mcp_security(
    results_v02: dict[str, Any],
    v2_gates_a_d_e: dict[str, Any],
) -> None:
    b4 = results_v02["benchmark4_reliability_viability_tara_and_agentic"]

    # Null-noise abstention >= 95% with zero false tau=+-100
    null_ab = b4["abstention_and_mode_c"]["null_noise_abstention_live"]
    for method_k in ("wxsum_pan_genome", "wxsum_multiline_consensus", "pathway_ulm_offline"):
        assert null_ab[method_k]["n_null_queries"] == 100
        assert null_ab[method_k]["abstention_rate"] >= 0.95
        assert null_ab[method_k]["n_false_tau_eq_100"] == 0

    # Mode C probes + Gate D1 refutation
    probes = b4["abstention_and_mode_c"]["mode_c_live_probes"]["probes"]
    for pdoc in probes.values():
        assert pdoc["mrna_vs_enzymatic_notice_present"] is True
    assert probes["replogle_k562_egfr_down"]["basal_status"] == "not_measured"
    assert probes["replogle_k562_egfr_down"]["confidence_status"] == "abstain"
    assert probes["replogle_k562_egfr_down"]["n_results_returned"] == 0

    d1_ref = v2_gates_a_d_e["gate_d_mode_c_and_szalai_decoupling"]["d1_moderated_mode_c"][
        "contexts"
    ]["tahoe_solid"]["queries"]["EGFR:down"]["grid_results"][
        "median_rms_off__delta_0.05__s1_no_contradiction"
    ]["canonical_positives_eval"]
    assert b4["abstention_and_mode_c"]["gate_d1_egfr_tki_refutation"][
        "auroc_two_tier"
    ] == pytest.approx(d1_ref["auroc_two_tier"], abs=1e-9)

    # Quantitative Tara rule proof
    tara = b4["tara_rule_quantitative_proof"]
    aud = tara["pack_not_measured_audit"]
    assert aud["emeraldbay"]["n_basal_not_measured"] == 149
    assert aud["replogle_rpe1"]["reclassified_nonfinite_to_nan"] == 213
    for pk_aud in aud.values():
        assert pk_aud["n_inf_gene_de"] == 0
        assert pk_aud["n_silently_imputed_to_zero"] == 0

    exp = tara["controlled_nan_vs_zero_imputation_experiment"]
    assert exp["mean_denominator_inflation_frac"] > 0.0
    assert exp["mean_query_l2_norm_distortion_frac"] > 0.0
    assert exp["max_abs_delta_raw_wxsum"] > 0.0
    assert exp["max_abs_delta_raw_wxcos"] > 0.0
    assert exp["n_queries_with_top20_rank_perturbation"] >= 1

    # Operational & Agentic hardening
    ops = b4["operational_and_agentic_metrics"]
    assert ops["air_gapped_privacy_audit"]["outbound_socket_attempts"] == 0
    assert ops["air_gapped_privacy_audit"]["passed"] is True
    mcp = ops["hardened_mcp_v2_security_and_payload"]
    assert mcp["simulation_summary_payload_bytes"] <= 4096
    assert mcp["simulation_summary_within_budget"] is True
    assert mcp["provenance_block_count_per_screening_response"] == 1
    assert mcp["export_report_sandbox_n_escapes"] == 0
    assert mcp["export_report_sandbox_rejection_rate"] == 1.0
    assert mcp["export_report_sandbox_valid_slug_ok"] is True


# ---------------------------------------------------------------------------
# 7. Block 5 — Layer 3 CellGemma Capability/Limit Parity (Zero-Skip in CI)
# ---------------------------------------------------------------------------


def test_block5_layer3_cellgemma_parity_with_gates(
    results_v02: dict[str, Any],
    v2_gate_b3: dict[str, Any],
    v2_gates_b_c: dict[str, Any],
    s3b_gate5: dict[str, Any],
) -> None:
    b5 = results_v02["benchmark5_layer3_cellgemma_capabilities_and_limits"]
    assert b5["evidence_tier"] == "virtual_cell_gpu"
    assert b5["additional_gpu_cost_usd_this_run"] == 0.0
    assert b5["wet_lab_equivalent"] is False

    b3 = b5["v2_gate_b3_compound_001_ablation"]
    assert b3["verdict"] == v2_gate_b3["decision"]["verdict"] == "PASS_STRUCTURAL_GENUINE"
    assert b3["total_unique_completed_tasks"] == 300
    assert b3["estimated_total_billed_gross_usd"] <= 0.50
    obs_b3 = v2_gate_b3["decision"]["observed_overall_i_neq_j"]
    assert b3["pds_cos_above_chance_retention"] == pytest.approx(
        obs_b3["pds_cos_above_chance_retention"], abs=1e-9
    )
    assert b3["des_top100_retention"] == pytest.approx(obs_b3["des_top100_retention"], abs=1e-9)
    assert b3["delta_spearman_residual_delta_retention"] == pytest.approx(
        obs_b3["delta_spearman_residual_delta_retention"], abs=1e-9
    )
    assert b3["top50_rbo_09_retention"] == pytest.approx(obs_b3["top50_rbo_09_retention"], abs=1e-9)
    assert b3["unseen_in_tahoe_and_l1000"]["n_drugs"] == 10

    gb = b5["gate_b_non_tumor_and_combinatorial"]
    assert gb["b1_rpe1_non_tumor_crispri"]["rpe1_pds_residual_delta_cosine"] == pytest.approx(
        v2_gates_b_c["decisions"]["gate_b1_verdict"]["observed"]["rpe1_pds_residual_delta_cosine"],
        abs=1e-9,
    )
    assert gb["b2a_dual_crispr"]["classification"] == "linear_composition_only"
    assert gb["b2b_dual_drug"]["wet_lab_combinatorial_ground_truth_benchmarked"] is False

    gc = b5["gate_c_dose_response"]
    assert gc["inter_005_5_over_intra_05_cos_dist_ratio_median"] == pytest.approx(
        v2_gates_b_c["decisions"]["gate_c_verdict"]["observed"][
            "inter_005_5_over_intra_05_cos_dist_ratio_median"
        ],
        abs=1e-9,
    )

    g5 = b5["gate_5_quantization"]
    assert g5["vram_model_allocated_gb"]["nf4"] == pytest.approx(
        s3b_gate5["smoke_hardware_and_audit_summary"]["configs"]["nf4"]["vram_model_allocated_gb"],
        abs=1e-9,
    )
    assert "lm_head" in g5["bnb_skip_modules"]


# ---------------------------------------------------------------------------
# 8. V2-Gate-H Public-Doc 1:1 Traceability & Release-Gate Checks (Zero-Skip)
# ---------------------------------------------------------------------------


def test_v2_gate_h_version_alignment_and_license_audit(results_v02: dict[str, Any]) -> None:
    """Verify 0.2.0 version alignment, SHA-256 pin parity, and THIRD_PARTY_LICENSES completeness."""
    import phenocel
    from phenocel.packs.registry import OFFICIAL_REMOTE_CATALOG, PINNED_MANIFEST_SHA256

    assert phenocel.__version__ == "0.2.0"

    pyproject_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.2.0"' in pyproject_txt
    assert 'license = "Apache-2.0"' in pyproject_txt
    assert '"THIRD_PARTY_LICENSES.md"' in pyproject_txt

    plugin_data = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
    assert plugin_data["version"] == "0.2.0"

    citation_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert 'version: "0.2.0"' in citation_txt

    skill_txt = (REPO_ROOT / "skills" / "phenocel" / "SKILL.md").read_text(encoding="utf-8")
    assert "version: 0.2.0" in skill_txt
    assert "0.2.0-dev" not in skill_txt

    # Pin parity between registry.py and frozen results_v0.2.json provenance
    v02_pins = PINNED_MANIFEST_SHA256["v0.2"]
    assert results_v02["provenance"]["packs_manifest_sha256"] == dict(v02_pins)
    assert all(e.license_tier == "commercial_safe" for e in OFFICIAL_REMOTE_CATALOG)

    # THIRD_PARTY_LICENSES.md must reference all 4 pack SHA-256s and bundled asset SHA-256s
    tpl_txt = (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert b"\r\n" not in (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_bytes()
    for digest in v02_pins.values():
        assert digest in tpl_txt, f"Missing pack SHA-256 {digest} in THIRD_PARTY_LICENSES.md"

    ids_manifest = _load_json(REPO_ROOT / "src" / "phenocel" / "ids" / "data" / "manifest.json")
    assert ids_manifest["parquet_sha256"] in tpl_txt
    func_manifest = _load_json(
        REPO_ROOT / "src" / "phenocel" / "functional" / "data" / "manifest.json"
    )
    for art_meta in func_manifest["artifacts"].values():
        assert art_meta["sha256"] in tpl_txt


def test_v2_gate_h_public_docs_1to1_traceability_and_hygiene(
    results_v02: dict[str, Any],
) -> None:
    """Verify key numbers from results_v0.2.json trace 1:1 into public docs with pure LF."""
    b1 = results_v02["benchmark1_ablation_moa_and_scaffold_hopping"]["live_pack_v0_2"]
    b3 = results_v02["benchmark3_mode_b_disease_reversal"]
    b4 = results_v02["benchmark4_reliability_viability_tara_and_agentic"]
    b5 = results_v02["benchmark5_layer3_cellgemma_capabilities_and_limits"]

    b1_std5 = b1["per_dose"]["5.0uM"]["exact_moa_ge2_standard"]
    wxsum_5_auroc = f"{b1_std5['wxsum_multiline_consensus']['macro_auroc']:.4f}"
    ecfp4_5_auroc = f"{b1_std5['ecfp4_tanimoto_2d_baseline']['macro_auroc']:.4f}"
    naive_5_auroc = f"{b1_std5['naive_full_cosine_uncalibrated']['macro_auroc']:.4f}"
    zen_macro = b3["drugreflector_zenodo_4"]["macro_4_cohorts_native_379"]
    zenodo_wxcos = f"{zen_macro['wxcos_multiline_consensus']['auroc']:.4f}"
    creeds_lincs_raw = b3["creeds_7_cohorts"]["symmetric_sigcom_lincs_disclosure"][
        "solid_5_macro_auroc"
    ]
    creeds_lincs = f"{creeds_lincs_raw:.4f}"
    mcp_sec = b4["operational_and_agentic_metrics"]["hardened_mcp_v2_security_and_payload"]
    mcp_bytes = f"{mcp_sec['simulation_summary_payload_bytes']:,}"
    b3_pds_raw = b5["v2_gate_b3_compound_001_ablation"]["pds_cos_above_chance_retention"] * 100.0
    b3_pds = f"{b3_pds_raw:.2f}%"

    doc_paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "BENCHMARKS.md",
        REPO_ROOT / "docs" / "MCP_AND_AGENTS.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "skills" / "phenocel" / "SKILL.md",
        REPO_ROOT / "skills" / "phenocel" / "backtests.md",
    ]
    home_name = Path.home().name
    for dp in doc_paths:
        raw_bytes = dp.read_bytes()
        assert b"\r\n" not in raw_bytes, f"CRLF detected in {dp.name}"
        text = raw_bytes.decode("utf-8")
        for frag in ("C:\\", "C:/", "/Users/", "/home/"):
            assert frag not in text, f"Host path {frag!r} leaked in {dp.name}"
        if len(home_name) >= 3:
            assert home_name not in text, f"User home leaked in {dp.name}"

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bench_md = (REPO_ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    backtests_md = (REPO_ROOT / "skills" / "phenocel" / "backtests.md").read_text(encoding="utf-8")
    changelog_md = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    mcp_md = (REPO_ROOT / "docs" / "MCP_AND_AGENTS.md").read_text(encoding="utf-8")

    expected_metrics = (
        wxsum_5_auroc,
        ecfp4_5_auroc,
        zenodo_wxcos,
        creeds_lincs,
        mcp_bytes,
        b3_pds,
    )
    for label, txt in (
        ("README.md", readme),
        ("docs/BENCHMARKS.md", bench_md),
        ("skills/phenocel/backtests.md", backtests_md),
    ):
        for expected in expected_metrics:
            assert expected in txt, f"Expected exact metric {expected!r} in {label}"
        assert "scheduled for `V2-S8`" not in txt

    assert "naive_full_cosine_uncalibrated" in bench_md
    assert naive_5_auroc in bench_md
    assert "## [0.2.0]" in changelog_md and "## [0.1.0]" in changelog_md
    assert "frozen-v0.1" in readme and "frozen-v0.1" in changelog_md
    assert "372" in mcp_md and "390" in mcp_md and "CC BY-NC 4.0" in mcp_md

    # Regression checks for Reviewer #2 Round 1 findings (BLOCK 1, BLOCK 2, WARN 1, NIT 1)
    assert "response=res" not in readme
    assert "pc.explain(res, candidate_id=" in readme
    assert "target_gene=" not in mcp_md
    assert "target_genes=" in mcp_md
    assert "tf_regulons_ccby4_ulm" not in mcp_md
    assert "known_target_uniprot_ids" in mcp_md
    skill_md = (REPO_ROOT / "skills" / "phenocel" / "SKILL.md").read_text(encoding="utf-8")
    assert "known_target_uniprot_ids" in skill_md
    tpl_md = (REPO_ROOT / "THIRD_PARTY_LICENSES.md").read_text(encoding="utf-8")
    assert "`213` non-finite `+inf` entries" in tpl_md and "`253`" in tpl_md


# ---------------------------------------------------------------------------
# 9. Optional Live-Pack Helper Smoke Test (Only Test Allowed to Skip in CI)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not LIVE_TAHOE_DIR.is_dir(),
    reason="Live compiled .cache/packs/v0.2/tahoe_100m_full/0.2.0 not present in CI",
)
def test_live_pack_manifest_sha256_matches_results_v02(results_v02: dict[str, Any]) -> None:
    import hashlib

    actual_sha = hashlib.sha256((LIVE_TAHOE_DIR / "manifest.json").read_bytes()).hexdigest()
    assert results_v02["provenance"]["packs_manifest_sha256"]["tahoe_100m_full"] == actual_sha
