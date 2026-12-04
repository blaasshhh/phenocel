"""Unit tests for ``scripts/run_s3c_external_benchmarks.py`` (100% Zero-GPU / Zero-Network)."""

from __future__ import annotations

import ast
import gzip
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from phenocel.index import ContextIndex

UNIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNIT_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UNIT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_benchmarks as rb  # noqa: E402
import run_s3c_external_benchmarks as s3c  # noqa: E402

FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "modal",
        "pandas",
        "sklearn",
        "scikit_learn",
        "rdkit",
        "datasets",
        "bitsandbytes",
        "vllm",
        "sglang",
    }
)


def test_run_s3c_ast_zero_heavy_deps() -> None:
    """scripts/run_s3c_external_benchmarks.py must never import heavy/GPU/pandas/sklearn deps."""
    script_path = SCRIPTS_DIR / "run_s3c_external_benchmarks.py"
    tree = ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    found.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in FORBIDDEN_IMPORTS
        ):
            found.append(node.module)
    assert not found, f"Forbidden heavy imports found: {found}"


def test_block1_domain_and_target_expression_classifiers() -> None:
    """Verify P1->P4 mutual exclusivity, explicit P2 exclusions, and basal threshold rules."""
    # Priority 1 beats Priority 2 when anti-infective label present.
    assert (
        s3c.classify_therapeutic_domain(
            "bacterial antifolate", ("bacterial antifolate", "dihydrofolate reductase inhibitor")
        )
        == "anti_infective_non_human_target"
    )
    assert (
        s3c.classify_therapeutic_domain("sterol demethylase inhibitor", ())
        == "anti_infective_non_human_target"
    )
    # Priority 2 intracellular oncology/proliferative/epigenetic.
    assert (
        s3c.classify_therapeutic_domain("HDAC inhibitor", ("HDAC inhibitor",))
        == "intracellular_oncology_proliferative_epigenetic"
    )
    assert (
        s3c.classify_therapeutic_domain("EGFR inhibitor", ("EGFR inhibitor",))
        == "intracellular_oncology_proliferative_epigenetic"
    )
    # Explicit exclusions from Priority 2 fall through to Priority 4.
    assert (
        s3c.classify_therapeutic_domain("protein synthesis inhibitor", ())
        == "other_metabolic_immune_or_unannotated"
    )
    assert (
        s3c.classify_therapeutic_domain("RNA polymerase inhibitor", ("RNA polymerase inhibitor",))
        == "other_metabolic_immune_or_unannotated"
    )
    # Priority 3 neuro/CV GPCR & ion channels.
    assert (
        s3c.classify_therapeutic_domain("adrenergic receptor antagonist", ())
        == "neuro_cardiovascular_gpcr_ion_channel"
    )
    assert (
        s3c.classify_therapeutic_domain("calcium channel blocker", ())
        == "neuro_cardiovascular_gpcr_ion_channel"
    )
    # Priority 4 remainder & unannotated.
    assert (
        s3c.classify_therapeutic_domain("cyclooxygenase inhibitor", ())
        == "other_metabolic_immune_or_unannotated"
    )
    assert (
        s3c.classify_therapeutic_domain(None, ())
        == "other_metabolic_immune_or_unannotated"
    )

    # Target expression classifier
    basal = {"EGFR": 0.895, "GPNMB": 0.001, "ZERO_G": 0.0, "ABL1": 0.359}
    assert s3c.classify_target_expression(["EGFR", "ZERO_G"], basal) == (
        "expressed_target",
        "expressed_target",
    )
    assert s3c.classify_target_expression(["GPNMB"], basal) == (
        "low_or_unexpressed_target",
        "low_nonzero_target",
    )
    assert s3c.classify_target_expression(["ZERO_G"], basal) == (
        "low_or_unexpressed_target",
        "strictly_zero_target",
    )
    assert s3c.classify_target_expression(["NOT_IN_VOCAB"], basal) == (
        "low_or_unexpressed_target",
        "unmapped_target",
    )
    assert s3c.classify_target_expression([], basal) == (
        "no_annotated_human_target",
        "no_annotated_human_target",
    )


def test_query_stratum_over_full_cohort_pool_constant_denominator_and_parity() -> None:
    """PRIMARY B1 mode preserves constant denominator P-1 and matches brute-force AUROC."""
    rng = np.random.default_rng(77)
    p = 24
    global_rows = np.arange(p, dtype=np.int64)
    mat = rng.choice([-2.0, -1.0, 0.0, 1.0, 2.0], size=(p, p)).astype(np.float64)

    # Full-cohort MoA classes: class_a spans strata [0,1,2,3], class_b spans [4,5,6]
    full_moa = {
        "exact_moa_ge2": {"class_a": [0, 1, 2, 3], "class_b": [4, 5, 6]},
    }
    sub_for_rank = mat.copy()
    np.fill_diagonal(sub_for_rank, -np.inf)
    ranks_mat, inv_rank_mat = rb._compute_single_pass_ranks_and_inv(
        sub_for_rank, global_rows, is_global_sorted=True
    )

    # Stratum S contains ONLY [0, 1, 4, 10, 11] — notice class_a has 2 queries in S,
    # while ALL 3 other class_a members (including 2,3 outside S) remain positives in full pool!
    stratum_s = [0, 1, 4, 10, 11]
    res = s3c.evaluate_query_stratum_over_full_cohort_pool(
        mat, p, ranks_mat, inv_rank_mat, full_moa, stratum_s
    )["exact_moa_ge2"]

    assert res["n_pool"] == p
    assert res["n_stratum_drugs"] == len(stratum_s)
    assert res["n_classes"] == 2
    assert res["n_queries"] == 3  # queries 0, 1, 4

    # Brute-force parity check for query-mean AUROC and pair-pooled micro-AUROC over full pool.
    q_pos_map = {0: [1, 2, 3], 1: [0, 2, 3], 4: [5, 6]}
    bf_q_aurocs: list[float] = []
    bf_all_scores: list[float] = []
    bf_pos_idx: list[int] = []
    for q, pos_list in q_pos_map.items():
        cand_scores: list[float] = []
        cand_pos: list[int] = []
        for k in range(p):
            if k == q:
                continue
            if k in pos_list:
                cand_pos.append(len(cand_scores))
                bf_pos_idx.append(len(bf_all_scores))
            cand_scores.append(float(mat[q, k]))
            bf_all_scores.append(float(mat[q, k]))
        bf_q_aurocs.append(
            rb.compute_exact_binary_auroc(
                np.asarray(cand_scores, dtype=np.float64),
                np.asarray(cand_pos, dtype=np.int64),
            )
        )
    bf_micro = rb.compute_exact_binary_auroc(
        np.asarray(bf_all_scores, dtype=np.float64),
        np.asarray(bf_pos_idx, dtype=np.int64),
    )
    assert res["query_mean_auroc"] == pytest.approx(float(np.mean(bf_q_aurocs)), abs=1e-12)
    assert res["micro_auroc"] == pytest.approx(bf_micro, abs=1e-12)
    # Macro averages class_a (mean of q=0,1) and class_b (q=4).
    bf_macro = 0.5 * (0.5 * (bf_q_aurocs[0] + bf_q_aurocs[1]) + bf_q_aurocs[2])
    assert res["macro_auroc"] == pytest.approx(bf_macro, abs=1e-12)


def test_block1_end_to_end_on_synthetic_indices(
    mini_tahoe_index: ContextIndex,
    mini_k562_index: ContextIndex,
) -> None:
    """Block 1 runs end-to-end on synthetic indices with frozen tau and zero NaN/Inf."""
    basal_override = {
        "tahoe_solid": {"ABL1": 0.4, "BCR": 0.2, "EGFR": 0.9},
        "k562_aligned": {"ABL1": 0.4, "BCR": 0.2, "EGFR": 0.0},
    }
    b1 = s3c.run_block1_apriori_stratification(
        mini_tahoe_index,
        mini_k562_index,
        controls_path=None,
        basal_expr_override=basal_override,
    )
    rb.assert_all_finite_json(b1)
    assert b1["metrics_evaluated"] == list(s3c.BLOCK1_METRICS)
    for ctx_id in ("tahoe_solid", "k562_aligned"):
        ctx = b1["contexts"][ctx_id]
        assert ctx["tau_frozen_pre_stratum_filtering"] is True
        for sz in ("all", "non_toxic_z_le_2"):
            coh = ctx["core_clinical"][sz]
            assert "target_expression_strata" in coh["axes"]
            assert "transcriptional_activity_stage2_l2_norm" in coh["axes"]
            assert "transcriptional_activity_stage1_stability_diagnostic" in coh["axes"]
            assert "transcriptional_activity_stage1_nnz_diagnostic" in coh["axes"]
            assert "therapeutic_domain_strata" in coh["axes"]
            # Check partition count sum equals cohort n_pool for therapeutic domain.
            dom_sum = sum(
                coh["axis_metadata"]["therapeutic_domain_strata"]["partition_counts"].values()
            )
            assert dom_sum == coh["n_pool"]


def test_shared_drug_bijection_priority_and_exclusive_ownership(
    mini_tahoe_index: ContextIndex,
) -> None:
    """Bijection enforces 6-tier priority, 1:1 UUID ownership, and extreme vs mean agg."""
    ext = s3c.load_extended_metadata(mini_tahoe_index)
    meta = mini_tahoe_index.metadata
    # Drugs 0 and 1 both have synthetic InChIKeys: SYNTHDRUG00000-UHFFFAOYSA-N, etc.
    # Plant a stereoisomer/salt collision: two PhenoCel drugs contending for SAME UUID u_shared
    # via Tier 4 (ik14) or Tier 1 (shared-ambiguous-syn), plus a multi-UUID Tier 0 drug (drug 0).
    ik0 = ext.inchikey[0]
    ik1 = ext.inchikey[1]
    ik2 = ext.inchikey[2]
    assert ik0 and ik1 and ik2

    l1000_cp = [
        {"uuid": "u-0a", "pert_name": "drug-00", "cmap_name": "drug-00"},
        {"uuid": "u-0b", "pert_name": "drug-00-salt", "cmap_name": "drug-00-salt"},
        {"uuid": "u-1", "pert_name": "aliasdrug1", "cmap_name": "aliasdrug1"},
        {"uuid": "u-syn", "pert_name": "shared-ambiguous-syn", "cmap_name": "shared-ambiguous-syn"},
        {"uuid": "u-brd", "pert_name": "brd-drug-3", "cmap_name": "brd-drug-3"},
        {"uuid": "u-ik14", "pert_name": "stereo-drug-4", "cmap_name": "stereo-drug-4"},
        {"uuid": "u-norm", "pert_name": "Drug_05!", "cmap_name": "Drug_05!"},
    ]
    comp_info = [
        {
            "pert_id": "BRD-K00000001",
            "cmap_name": "drug-00",
            "inchi_key": ik0,
            "compound_aliases": "",
        },
        {
            "pert_id": "BRD-K00000002",
            "cmap_name": "drug-00-salt",
            "inchi_key": ik0,
            "compound_aliases": "",
        },
        {
            "pert_id": "BRD-K00000003",
            "cmap_name": "brd-drug-3",
            "inchi_key": "",
            "compound_aliases": "",
        },
        {
            "pert_id": "BRD-K00000004",
            "cmap_name": "stereo-drug-4",
            "inchi_key": f"{ext.inchikey[4][:14]}-DIFFSTEREO-N",
            "compound_aliases": "",
        },
    ]
    catalog_broad = {
        meta.perturbation_id[3]: {"broad_id": "BRD-K00000003-001-01-9", "broad_pert_iname": None}
    }

    bij = s3c.build_shared_drug_universe_bijection(
        mini_tahoe_index, ext, catalog_broad, l1000_cp, comp_info
    )
    # Drug 0 owns BOTH u-0a and u-0b at Tier 0 (ik27)
    pid0 = meta.perturbation_id[0]
    assert bij.pid_to_uuids[pid0] == ("u-0a", "u-0b")
    assert bij.pid_to_tier[pid0] == 0
    assert bij.n_multi_uuid_drugs == 1

    # Drug 1 matches u-1 at Tier 1 (benchmark_alias)
    pid1 = meta.perturbation_id[1]
    assert bij.pid_to_uuids[pid1] == ("u-1",)
    assert bij.pid_to_tier[pid1] == 1

    # Drug 3 matches u-brd at Tier 3 (broad_id 13-char)
    pid3 = meta.perturbation_id[3]
    assert bij.pid_to_uuids[pid3] == ("u-brd",)
    assert bij.pid_to_tier[pid3] == 3

    # Drug 4 matches u-ik14 at Tier 4 (unclaimed ik14)
    pid4 = meta.perturbation_id[4]
    assert bij.pid_to_uuids[pid4] == ("u-ik14",)
    assert bij.pid_to_tier[pid4] == 4

    # Drug 5 matches u-norm at Tier 5 (unclaimed norm_name "drug05")
    pid5 = meta.perturbation_id[5]
    assert bij.pid_to_uuids[pid5] == ("u-norm",)
    assert bij.pid_to_tier[pid5] == 5

    # Strict 1:1 UUID ownership invariant: no UUID appears under 2 PhenoCel drugs!
    all_owned = [u for uids in bij.pid_to_uuids.values() for u in uids]
    assert len(all_owned) == len(set(all_owned))

    # Multi-UUID aggregation: extreme vs mean, plus neutral 0.0 for omitted UUIDs
    z_map = {"u-0a": 2.0, "u-0b": 5.0, "u-1": -4.0}
    shared_list = [pid0, pid1, pid3]
    mim_ext = s3c.aggregate_lincs_scores_to_shared_drugs(
        z_map, bij, shared_list, direction="mimic", agg="extreme"
    )
    mim_mean = s3c.aggregate_lincs_scores_to_shared_drugs(
        z_map, bij, shared_list, direction="mimic", agg="mean"
    )
    rev_ext = s3c.aggregate_lincs_scores_to_shared_drugs(
        z_map, bij, shared_list, direction="reverse", agg="extreme"
    )
    assert mim_ext.tolist() == pytest.approx([5.0, -4.0, 0.0])
    assert mim_mean.tolist() == pytest.approx([3.5, -4.0, 0.0])
    assert rev_ext.tolist() == pytest.approx([2.0, -4.0, 0.0])


def test_parse_l1000_xpr_tsv_gz_sorting_and_conflict_drop(tmp_path: Path) -> None:
    """S3 xpr TSV.GZ parser sorts strictly by signed score and drops cross-sign conflicts."""
    tsv = (
        "\tABL1\nTP53\t1.5\nMYC\t-2.4\nCDKN1A\t3.2\n"
        "MKI67\t-0.8\nCONF\t0.5\nCONF\t-0.5\nZERO\t0.0\n"
    )
    p = tmp_path / "ABL1.tsv.gz"
    p.write_bytes(gzip.compress(tsv.encode("utf-8")))
    up, dn = s3c.parse_l1000_xpr_tsv_gz(p)
    assert [g for g, _ in up] == ["CDKN1A", "TP53"]
    assert [g for g, _ in dn] == ["MYC", "MKI67"]


def test_opentargets_strict_salt_blocked_matcher_and_modality_breakdown(
    mini_tahoe_index: ContextIndex,
) -> None:
    """Adjustment #3: salt tokens blocked, no substrings, small molecule only, disease stage."""
    # Verify salt blocklist and short token rejection.
    for bad in ("sodium", "Sodium", "LYSINE", "citrate", "acid", "HCl", "a", "ab", "water"):
        if bad.lower() in s3c.BARE_SALT_BLOCKLIST or len(s3c.alnum_norm(bad)) < 3:
            assert s3c.is_valid_match_token(bad) is None
    assert s3c.is_valid_match_token("valproic acid") == ("valproic acid", "valproicacid")

    exact_map, norm_map = s3c._build_phenocel_strict_drug_lookup(mini_tahoe_index, {})
    ot_disease = {
        "id": "MONDO_TEST",
        "name": "test cancer",
        "drugAndClinicalCandidates": {
            "count": 5,
            "rows": [
                # Row 1: Small molecule APPROVED in this disease -> matches drug-00 via exact_lower
                {
                    "id": "r1",
                    "maxClinicalStage": "APPROVAL",
                    "drug": {
                        "id": "CHEMBL1",
                        "name": "DRUG-00",
                        "drugType": "Small molecule",
                        "maximumClinicalStage": "APPROVAL",
                        "synonyms": [{"label": "sodium"}],
                        "tradeNames": [],
                    },
                },
                # Row 2: Small molecule PHASE_3 in this disease (globally APPROVED elsewhere!)
                # Must appear ONLY in phase3_plus, NOT in approved!
                {
                    "id": "r2",
                    "maxClinicalStage": "PHASE_3",
                    "drug": {
                        "id": "CHEMBL2",
                        "name": "unrelated-name",
                        "drugType": "Small molecule",
                        "maximumClinicalStage": "APPROVAL",
                        "synonyms": [{"label": "Drug 01"}],  # matches via alnum_norm "drug01"
                        "tradeNames": [],
                    },
                },
                # Row 3: Antibody APPROVED -> MUST NOT enter small-molecule ground truth,
                # MUST be counted in opentargets_drug_type_breakdown["approved_only"]["antibody"]!
                {
                    "id": "r3",
                    "maxClinicalStage": "APPROVAL",
                    "drug": {
                        "id": "CHEMBL3",
                        "name": "drug-02",
                        "drugType": "Antibody",
                        "maximumClinicalStage": "APPROVAL",
                        "synonyms": [],
                        "tradeNames": [],
                    },
                },
                # Row 4: Small molecule whose only synonym is a bare salt + substring trap
                {
                    "id": "r4",
                    "maxClinicalStage": "APPROVAL",
                    "drug": {
                        "id": "CHEMBL4",
                        "name": "super-drug-03-extended",  # substring of drug-03 MUST NOT match!
                        "drugType": "Small molecule",
                        "maximumClinicalStage": "APPROVAL",
                        "synonyms": [{"label": "sodium"}, {"label": "citrate"}],
                        "tradeNames": [],
                    },
                },
            ],
        },
    }

    gt = s3c.match_opentargets_disease_ground_truth(
        ot_disease, mini_tahoe_index, exact_map, norm_map
    )
    app_pids = [x["perturbation_id"] for x in gt["ground_truth_approved"]]
    p3_pids = [x["perturbation_id"] for x in gt["ground_truth_phase3_plus"]]

    assert app_pids == [mini_tahoe_index.metadata.perturbation_id[0]]
    assert set(p3_pids) == {
        mini_tahoe_index.metadata.perturbation_id[0],
        mini_tahoe_index.metadata.perturbation_id[1],
    }
    bd = gt["opentargets_drug_type_breakdown"]
    assert bd["approved_only"]["antibody"] == 1
    assert bd["approved_only"]["small_molecule"] == 2
    assert bd["phase3_plus"]["small_molecule"] == 3
    assert bd["all_clinical_candidates"]["total_unique_drugs"] == 4


def test_mode_b_adjustment2_two_tier_relegation_fairness() -> None:
    """Adjustment #2: guardrailed variants keep K and |P| fixed while relegating flagged rows."""
    # Universe of 10 drugs, 2 positives: p0 (unflagged, tau=-50) and p1 (flagged toxic, tau=-99).
    u_ids = [f"d{i}" for i in range(10)]
    pos_ids = {"d0", "d1"}
    taus = np.array([-50.0, -99.0, -90.0, -40.0, -30.0, -20.0, -10.0, 10.0, 20.0, 30.0])
    raws = taus * 0.5
    # d1 (positive) and d2 (negative) are flagged high-toxicity (Z > 3.0).
    flagged = np.array([False, True, True, False, False, False, False, False, False, False])

    # Unfiltered: order is d1(-99), d2(-90), d0(-50), d3(-40)... -> d1 rank 1, d0 rank 3.
    res_unfilt, top25_unfilt = s3c.evaluate_mode_b_method_on_universe(
        universe_ids=u_ids,
        positive_ids=pos_ids,
        auroc_scores=-taus,
        sort_primary=taus,
        sort_secondary=raws,
        relegate_mask=None,
        strict_sign_eligible_mask=taus < 0.0,
    )
    assert res_unfilt["n_universe"] == 10
    assert res_unfilt["n_positives"] == 2
    assert res_unfilt["best_rank"] == 1
    assert res_unfilt["recall_at_25"] == pytest.approx(1.0)
    assert len(top25_unfilt) == 7  # 7 drugs have tau < 0

    # Guardrailed (two-tier relegation):
    # Full-permutation order: unflagged [d0(-50), d3..d9] FIRST, then flagged [d1(-99), d2(-90)]!
    # So d0 becomes rank 1, d1 becomes rank 9 (median rank 5.0), K STILL 10, |P| STILL 2!
    # Actionable list (strict_sign & unflagged): [d0, d3, d4, d5, d6] (5 drugs) -> ONLY d0 in top25,
    # so recall_at_25 = 1 / 2 = 0.5 (fixed |P| = 2 denominator!).
    auroc_releg = np.where(flagged, -1000.0 - taus, 1000.0 - taus)
    res_guard, top25_guard = s3c.evaluate_mode_b_method_on_universe(
        universe_ids=u_ids,
        positive_ids=pos_ids,
        auroc_scores=auroc_releg,
        sort_primary=taus,
        sort_secondary=raws,
        relegate_mask=flagged,
        strict_sign_eligible_mask=taus < 0.0,
    )
    assert res_guard["n_universe"] == 10
    assert res_guard["n_positives"] == 2
    assert res_guard["best_rank"] == 1
    assert res_guard["median_rank"] == pytest.approx(5.0)
    assert res_guard["n_eligible_strict_sign"] == 5
    assert top25_guard == [0, 3, 4, 5, 6]
    assert res_guard["hit_at_25"] == pytest.approx(1.0)
    assert res_guard["recall_at_25"] == pytest.approx(0.5)  # 1 / fixed |P|=2!
    # Exact Mann-Whitney U check: d0 beats all 8 negatives (8); d1 beats only d2 (1) -> U=9 / 16.
    assert res_guard["auroc"] == pytest.approx(9.0 / 16.0, abs=1e-12)


def test_top25_cytotoxicity_audit_separates_indicated_vs_unindicated(
    mini_tahoe_index: ContextIndex,
) -> None:
    """Top-25 cytotoxicity audit accurately computes unindicated Szalai & MoA fractions."""
    meta = mini_tahoe_index.metadata
    pids = list(meta.perturbation_id)
    # Row n_drugs - 1 in conftest is the planted pan-toxic drug triggering all 10 Szalai markers!
    tox_row = mini_tahoe_index.n_drugs - 1
    assert float(meta.viability_stress_score[tox_row]) > 2.0
    scores = np.linspace(-95.0, -10.0, len(pids), dtype=np.float64)

    # Audit [0, 1, tox_row] where row 0 is approved+phase3_plus, row 1 & tox_row are unindicated.
    audit = s3c._audit_top25_cytotoxicity(
        top25_local=[0, 1, tox_row],
        shared_pids=pids,
        scores_for_preview=scores,
        context_index=mini_tahoe_index,
        approved_pids={pids[0]},
        phase3_plus_pids={pids[0]},
    )
    rb.assert_all_finite_json(audit)
    assert audit["n_top25_evaluated"] == 3
    assert audit["n_top25_indicated_approved"] == 1
    assert audit["n_top25_indicated_phase3_plus"] == 1
    assert audit["frac_szalai_moderate_or_high_z_gt_2"] >= 1.0 / 3.0
    assert audit["frac_unindicated_szalai_z_gt_2"] >= 1.0 / 3.0
    assert len(audit["top5_preview"]) == 3
    assert audit["top5_preview"][0]["in_approved"] is True
    assert audit["top5_preview"][2]["in_phase3_plus"] is False


def test_offline_mode_forbids_http_and_raises_missing_cache(
    synthetic_indices_root: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--offline mode makes strictly ZERO HTTP calls and raises FileNotFoundError cleanly."""

    def _forbid_http(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("httpx.Client must NEVER be instantiated in --offline mode")

    monkeypatch.setattr(httpx, "Client", _forbid_http)

    # b1_strata works 100% offline with zero cache needed!
    out_b1 = tmp_path / "b1_offline.json"
    rc = s3c.main(
        [
            "--indices-root",
            str(synthetic_indices_root),
            "--index-version",
            "v0.1",
            "--cache-dir",
            str(tmp_path / "empty_cache"),
            "--only",
            "b1_strata",
            "--offline",
            "--output",
            str(out_b1),
        ]
    )
    assert rc == 0
    assert out_b1.is_file()
    assert b"\r\n" not in out_b1.read_bytes()

    # mode_a_lincs with missing cache raises FileNotFoundError cleanly.
    with pytest.raises(FileNotFoundError, match="--offline mode requires cached"):
        s3c.main(
            [
                "--indices-root",
                str(synthetic_indices_root),
                "--index-version",
                "v0.1",
                "--cache-dir",
                str(tmp_path / "empty_cache"),
                "--only",
                "mode_a_lincs",
                "--offline",
                "--output",
                str(tmp_path / "should_fail.json"),
            ]
        )

    with pytest.raises(ValueError, match="Unsupported --only"):
        s3c.parse_only_blocks("b1_strata,nonexistent_block")


def test_opentargets_primary_salt_strip_prevents_synonym_collision(
    mini_tahoe_index: ContextIndex,
) -> None:
    """Salt-stripped primary OT name must match before noisy ChEMBL synonyms (WARN-2)."""
    assert s3c.strip_trailing_salt_words("DAUNORUBICIN HYDROCHLORIDE") == "daunorubicin"
    assert s3c.strip_trailing_salt_words("QUIZARTINIB DIHYDROCHLORIDE") == "quizartinib"
    assert s3c.strip_trailing_salt_words("sodium") is None
    assert s3c.strip_trailing_salt_words("sodium chloride") is None

    # Synthetic OT payload mimicking CHEMBL1563: primary name is drug-00 hydrochloride,
    # while a noisy synonym points to drug-01. Must match drug-00 (NOT drug-01).
    meta = mini_tahoe_index.metadata
    d0_name = meta.name[0]
    d1_name = meta.name[1]
    d0_pid = meta.perturbation_id[0]
    ot_dis = {
        "name": "acute myeloid leukemia",
        "drugAndClinicalCandidates": {
            "count": 1,
            "rows": [
                {
                    "maxClinicalStage": "APPROVAL",
                    "drug": {
                        "id": "CHEMBL1563_TEST",
                        "name": f"{d0_name.upper()} HYDROCHLORIDE",
                        "drugType": "Small molecule",
                        "synonyms": [{"label": d1_name}],
                        "tradeNames": [],
                    },
                }
            ],
        },
    }
    exact_map, norm_map = s3c._build_phenocel_strict_drug_lookup(mini_tahoe_index, {})
    gt = s3c.match_opentargets_disease_ground_truth(ot_dis, mini_tahoe_index, exact_map, norm_map)
    assert len(gt["ground_truth_approved"]) == 1
    assert gt["ground_truth_approved"][0]["perturbation_id"] == d0_pid
    assert gt["ground_truth_approved"][0]["match_method"].startswith("primary_")


@pytest.mark.skipif(
    not (REPO_ROOT / "benchmarks" / "s3c_stratification_modeb_lincs.json").is_file(),
    reason="Real S3C summary artifact not yet generated",
)
def test_real_s3c_artifacts_hygiene_and_invariants() -> None:
    """Verify frozen S3C JSON artifacts have zero NaN, LF-only, zero user-path leaks."""
    for rel in (
        "benchmarks/s3c_mode_b_cohorts_v0.1.json",
        "benchmarks/s3c_stratification_modeb_lincs.json",
    ):
        path = REPO_ROOT / rel
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel}"
        text = raw.decode("utf-8")
        assert "C:\\Users\\" not in text and "C:/Users/" not in text, f"Local path leak in {rel}"
        payload = json.loads(text)
        rb.assert_all_finite_json(payload)
