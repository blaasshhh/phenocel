"""Unit tests for V2-S3 commercial-safe metadata ETL, streaming pack builders, and licenses.

Zero-network unit tests runnable both in base core CPU environment (``uv run --no-sync pytest``)
and with optional ETL extras (``uv run --no-sync --with "rdkit>=2024.3" --with "h5py>=3.10"
pytest tests/unit/test_v2_etl_packs.py -v``). Optional live-pack tests validate compiled
``.cache/packs/v0.2/*`` directories whenever present on disk.
"""

from __future__ import annotations

import importlib.util
import math
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import build_v2_packs as pack_etl  # noqa: E402
import etl_v2_metadata as meta_etl  # noqa: E402

from phenocel.packs.builder import PackBuilder  # noqa: E402
from phenocel.packs.manifest import verify_pack_integrity  # noqa: E402
from phenocel.packs.store import PackStore  # noqa: E402
from phenocel.packs.types import (  # noqa: E402
    CellLineStatsLayer,
    PackPerturbationInput,
    ViabilityRowInput,
)

_HAS_RDKIT = importlib.util.find_spec("rdkit") is not None
_HAS_H5PY = importlib.util.find_spec("h5py") is not None
_REPO_ROOT = Path(__file__).resolve().parents[2]
_LIVE_PACK_ROOT = _REPO_ROOT / ".cache" / "packs" / "v0.2"


# ---------------------------------------------------------------------------
# 1. etl_v2_metadata: FDA Orange Book, Open Targets 26.09, RDKit & Guardrails
# ---------------------------------------------------------------------------


def test_fda_orange_book_parser_handles_salts_and_multi_ingredient(tmp_path: Path) -> None:
    sample_txt = (
        "Ingredient~DF;Route~Trade_Name~Applicant~Strength~Appl_Type~"
        "Appl_No~Product_No~TE_Code~Approval_Date~RLD~RS~Type~Applicant_Full_Name\n"
        "TRAMETINIB DIMETHYL SULFOXIDE~TABLET;ORAL~MEKINIST~NOVARTIS~2MG~N~"
        "204114~002~~May 29, 2013~Yes~Yes~RX~NOVARTIS\n"
        "LAPATINIB DITOSYLATE~TABLET;ORAL~TYKERB~NOVARTIS~250MG~N~"
        "022059~001~~Mar 13, 2007~Yes~Yes~RX~NOVARTIS\n"
        "TRIFLURIDINE; TIPIRACIL HYDROCHLORIDE~TABLET;ORAL~LONSURF~TAIHO~15MG;6.14MG~N~"
        "207981~001~~Sep 22, 2015~Yes~Yes~RX~TAIHO\n"
    )
    zip_path = tmp_path / "fda_orange_book.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("products.txt", sample_txt)

    parsed = meta_etl.parse_fda_orange_book_zip(zip_path)
    assert meta_etl.match_fda_orange_book("Trametinib", parsed)
    assert meta_etl.match_fda_orange_book("Lapatinib", parsed)
    assert meta_etl.match_fda_orange_book("Lapatinib ditosylate", parsed)
    assert meta_etl.match_fda_orange_book("Trifluridine", parsed)
    assert meta_etl.match_fda_orange_book("Tipiracil", parsed)
    assert not meta_etl.match_fda_orange_book("ToolCompoundXYZ-999", parsed)


def test_open_targets_v26_09_parser_and_safe_matching() -> None:
    hits = [
        {
            "id": "CHEMBL9999999",
            "name": "TRAMETINIB ANALOG",
            "object": {
                "id": "CHEMBL9999999",
                "name": "TRAMETINIB ANALOG",
                "maximumClinicalStage": "PHASE_1",
                "drugType": "Small molecule",
                "synonyms": [{"label": "TRAMETINIB", "source": "ChEMBL"}],
                "mechanismsOfAction": {"rows": []},
            },
        },
        {
            "id": "CHEMBL2103875",
            "name": "TRAMETINIB",
            "object": {
                "id": "CHEMBL2103875",
                "name": "TRAMETINIB",
                "maximumClinicalStage": "APPROVAL",
                "drugType": "Small molecule",
                "synonyms": [
                    {"label": "MEKINIST", "source": "FDA"},
                    {"label": "GSK1120212", "source": "ChEMBL"},
                ],
                "mechanismsOfAction": {
                    "rows": [
                        {
                            "mechanismOfAction": (
                                "Dual specificity mitogen-activated protein "
                                "kinase kinase inhibitor"
                            ),
                            "actionType": "INHIBITOR",
                            "targets": [
                                {"approvedSymbol": "MAP2K1"},
                                {"approvedSymbol": "MAP2K2"},
                            ],
                        }
                    ]
                },
            },
        },
    ]

    # Exact Drug.name MUST win over synonym hit on another molecule
    matched = meta_etl.match_open_targets_candidates("Trametinib", hits)
    assert matched is not None
    assert matched["id"] == "CHEMBL2103875"
    assert matched["maximumClinicalStage"] == "APPROVAL"
    assert matched["target_symbols"] == ["MAP2K1", "MAP2K2"]
    assert "kinase kinase inhibitor" in matched["mechanisms_of_action"][0]

    # Exact synonym fallback works when no name matches
    syn_match = meta_etl.match_open_targets_candidates("GSK1120212", hits)
    assert syn_match is not None
    assert syn_match["id"] == "CHEMBL2103875"

    # Unrelated compound returns None (no forced top-1 collision)
    assert meta_etl.match_open_targets_candidates("CompletelyUnrelatedDrug", hits) is None

    # Clinical phase reconciliation hierarchy
    assert (
        meta_etl.reconcile_clinical_phase(
            fda_approved=True, ot_stage="PHASE_3", upstream_approved=False, upstream_trials=True
        )
        == "FDA Approved (Orange Book)"
    )
    assert (
        meta_etl.reconcile_clinical_phase(
            fda_approved=False, ot_stage="APPROVAL", upstream_approved=False, upstream_trials=True
        )
        == "Approved"
    )
    assert (
        meta_etl.reconcile_clinical_phase(
            fda_approved=False, ot_stage="PHASE_2", upstream_approved=False, upstream_trials=True
        )
        == "Phase 2"
    )


@pytest.mark.skipif(not _HAS_RDKIT, reason="RDKit optional dependency not installed")
def test_rdkit_chemistry_canonical_inchikey_murcko_and_clustering() -> None:
    smiles_map = {
        "imatinib_parent": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        # Mesylate salt of the exact same molecule -> same desalted InChIKey-27 & cluster
        "imatinib_mesylate": (
            "CS(=O)(=O)O.Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
        ),
        # Distinct drug scaffold (aspirin)
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        # Acyclic compound -> no rings -> murcko_scaffold must be None
        "metformin": "CN(C)C(=N)NC(=N)N",
        # Missing SMILES -> all None
        "unknown": None,
    }
    res1 = meta_etl.compute_rdkit_chemistry(smiles_map)
    res2 = meta_etl.compute_rdkit_chemistry(smiles_map)
    assert res1 == res2  # 100% deterministic

    p_chem = res1["imatinib_parent"]
    m_chem = res1["imatinib_mesylate"]
    assert p_chem["inchikey"] is not None
    assert len(str(p_chem["inchikey"])) == 27
    assert p_chem["inchikey"] == m_chem["inchikey"]
    assert p_chem["murcko_scaffold"] == m_chem["murcko_scaffold"]
    assert p_chem["scaffold_cluster_id"] == m_chem["scaffold_cluster_id"]
    assert p_chem["scaffold_cluster_id"] != res1["aspirin"]["scaffold_cluster_id"]
    assert str(p_chem["scaffold_cluster_id"]).startswith("SC_")

    assert res1["metformin"]["murcko_scaffold"] is None
    assert res1["metformin"]["inchikey"] is not None
    assert res1["unknown"]["smiles_canonical"] is None
    assert res1["unknown"]["scaffold_cluster_id"] is None


@pytest.mark.parametrize(
    "bad_source",
    [
        "tahoe+broad_hub",
        "broad_repurposing_20200324",
        "parse",
        "state",
        "chembl_dump",
        "alphafold_kinome",
        "depmap_prism",
    ],
)
def test_assert_commercial_safe_metadata_rejects_prohibited_sources(bad_source: str) -> None:
    perts = [
        PackPerturbationInput(
            perturbation_id="p1",
            name="DrugA",
            modality="small_molecule",
            metadata_source=bad_source,
        )
    ]
    with pytest.raises(ValueError, match="contamination check FAILED"):
        meta_etl.assert_commercial_safe_metadata(perts, license_tier="commercial_safe")


def test_prism_24q2_april_2_2026_license_guardrail() -> None:
    # 1. Default commercial_safe stays commercial_safe
    tier, lic, attr = meta_etl.resolve_prism_license_policy(
        include_prism_24q2=False,
        allow_non_commercial=False,
        base_license_tier="commercial_safe",
        base_upstream_license="CC0-1.0",
        base_attribution="Tahoe-100M",
    )
    assert tier == "commercial_safe"
    assert lic == "CC0-1.0"
    assert "DepMap" not in attr

    # 2. --include-prism-24q2 WITHOUT --allow-non-commercial MUST fail immediately
    with pytest.raises(PermissionError, match="April 2, 2026"):
        meta_etl.resolve_prism_license_policy(
            include_prism_24q2=True,
            allow_non_commercial=False,
        )

    with pytest.raises(PermissionError, match="allow_non_commercial"):
        meta_etl.build_tahoe_viability_rows(
            ["Trametinib"],
            {},
            emeraldbay_by_name={},
            emeraldbay_by_ik14={},
            include_prism_24q2=True,
            allow_non_commercial=False,
        )

    # 3. --include-prism-24q2 WITH --allow-non-commercial MUST downgrade to academic_nc
    nc_tier, nc_lic, nc_attr = meta_etl.resolve_prism_license_policy(
        include_prism_24q2=True,
        allow_non_commercial=True,
        base_license_tier="commercial_safe",
        base_upstream_license="CC0-1.0",
        base_attribution="Tahoe-100M",
    )
    assert nc_tier == "academic_nc"
    assert "April 2, 2026" in nc_lic
    assert "Non-Commercial" in nc_lic
    assert "April 2, 2026" in nc_attr

    # 4. commercial_safe validator MUST also reject depmap_prism in viability_rows
    clean_perts = [
        PackPerturbationInput(perturbation_id="p1", name="Trametinib", metadata_source="tahoe")
    ]
    prism_viab = [
        ViabilityRowInput(
            viability_status="measured",
            experimental_source="depmap_prism",
            viability_score=0.4,
            selectivity_index=1.2,
        )
    ]
    with pytest.raises(ValueError, match="depmap_prism"):
        meta_etl.assert_commercial_safe_metadata(
            clean_perts,
            license_tier="commercial_safe",
            viability_rows=prism_viab,
        )

    # 5. Default build_tahoe_viability_rows preserves Tara not_measured for unmatched drugs
    eb_metric = meta_etl.compute_viability_metrics(
        np.array([-1.8] * 4 + [-0.05] * 26, dtype=np.float64),
        min_lines=10,
        is_prism=False,
    )
    vrows = meta_etl.build_tahoe_viability_rows(
        ["Trametinib", "UnmatchedDrugX"],
        {},
        emeraldbay_by_name={"trametinib": eb_metric},
        emeraldbay_by_ik14={},
        include_prism_24q2=False,
    )
    assert vrows[0].viability_status == "measured"
    assert vrows[0].experimental_source == "emeraldbay_5d"
    assert vrows[0].viability_score is not None and math.isfinite(vrows[0].viability_score)
    assert vrows[1] == ViabilityRowInput(
        viability_status="not_measured",
        experimental_source=None,
        viability_score=None,
        selectivity_index=None,
    )


# ---------------------------------------------------------------------------
# 2. build_v2_packs: G_sub, Basal Anti-Overflow, EmeraldBay Norm, Replogle & Round-Trip
# ---------------------------------------------------------------------------


def test_select_compact_gene_indices_deterministic_priority(tmp_path: Path) -> None:
    # Build synthetic OmniPath PROGENy TSV
    progeny_tsv = tmp_path / "omnipath_progeny.tsv"
    progeny_tsv.write_text(
        "uniprot\tgenesymbol\tentity_type\tsource\tlabel\tvalue\trecord_id\n"
        "P1\tPROG_A\tprotein\tPROGENy\tpathway\tMAPK\t1\n"
        "P1\tPROG_A\tprotein\tPROGENy\tweight\t3.5\t1\n"
        "P1\tPROG_A\tprotein\tPROGENy\tp_value\t0.001\t1\n"
        "P2\tPROG_B\tprotein\tPROGENy\tpathway\tMAPK\t2\n"
        "P2\tPROG_B\tprotein\tPROGENy\tweight\t-2.8\t2\n"
        "P2\tPROG_B\tprotein\tPROGENy\tp_value\t0.002\t2\n",
        encoding="utf-8",
        newline="\n",
    )

    genes = [
        *pack_etl.SZALAI_ALL_10,  # 10 genes (indices 0..9)
        "PROG_A",
        "PROG_B",  # 2 PROGENy genes (indices 10..11)
        "HIGH_MAD_1",
        "HIGH_MAD_2",
        "LOW_MAD_1",
        "LOW_MAD_2",
        "ALL_NAN_GENE",
    ]
    m_rows = 20
    rng = np.random.default_rng(42)
    mat = np.zeros((m_rows, len(genes)), dtype=np.float32)
    # Give Szalai/PROGENy flat 0.0 to prove Priority 1 & 2 always beat MAD!
    mat[:, 12] = np.linspace(-10.0, 10.0, m_rows)  # HIGH_MAD_1
    mat[:, 13] = np.linspace(-6.0, 6.0, m_rows)  # HIGH_MAD_2
    mat[:, 14] = rng.normal(0.0, 0.05, size=m_rows)  # LOW_MAD_1
    mat[:, 15] = rng.normal(0.0, 0.01, size=m_rows)  # LOW_MAD_2
    mat[:, 16] = np.nan  # ALL_NAN_GENE

    idx1 = pack_etl.select_compact_gene_indices(genes, mat, progeny_tsv, g_sub=14)
    idx2 = pack_etl.select_compact_gene_indices(genes, mat, progeny_tsv, g_sub=14)
    assert np.array_equal(idx1, idx2)
    assert idx1.dtype == np.int32
    assert idx1.shape == (14,)
    assert np.all(np.diff(idx1) > 0)  # strictly sorted unique

    selected_names = {genes[int(i)] for i in idx1}
    assert set(pack_etl.SZALAI_ALL_10).issubset(selected_names)
    assert {"PROG_A", "PROG_B"}.issubset(selected_names)
    assert {"HIGH_MAD_1", "HIGH_MAD_2"}.issubset(selected_names)
    assert "ALL_NAN_GENE" not in selected_names


def test_basal_log1p_float16_anti_overflow_and_tara_zero_vs_nan() -> None:
    # 3 lines x 4 genes:
    # g0: baseMean = 150,000.0 (> float16 max 65,504!) -> log1p(150000) ~ 11.918 (safe float16)
    # g1: exact 0.0 -> log1p(0.0) == 0.0 and measured_mask == True
    # g2: all NaN -> NaN and measured_mask == False (not_measured!)
    # g3: one line NaN, two lines [10.0, 30.0] -> median 20.0 -> log1p(20.0) ~ 3.045
    line_medians = np.array(
        [
            [150_000.0, 0.0, np.nan, np.nan],
            [150_000.0, 0.0, np.nan, 10.0],
            [150_000.0, 0.0, np.nan, 30.0],
        ],
        dtype=np.float64,
    )
    b_mean, b_frac, b_mask = pack_etl.compute_log1p_basal_from_medians(line_medians)

    assert b_mean.dtype == np.float16
    assert b_frac.dtype == np.float16
    assert b_mask.dtype == np.bool_
    assert np.array_equal(b_mask, np.array([True, True, False, True]))

    assert np.isfinite(b_mean[0])
    assert float(b_mean[0]) == pytest.approx(math.log1p(150_000.0), rel=1e-2)
    assert float(b_mean[1]) == 0.0
    assert np.isnan(b_mean[2])
    assert float(b_mean[3]) == pytest.approx(math.log1p(20.0), rel=1e-2)
    # basal_expressed_frac MUST be all-NaN (not_measured under Tara)
    assert bool(np.all(np.isnan(b_frac)))


def test_emeraldbay_cpm_median_of_ratios_removes_2x_library_size_shift() -> None:
    rng = np.random.default_rng(7)
    g = 200
    # Control counts across 200 genes (180 expressed + 20 unexpressed)
    counts_c = np.zeros(g, dtype=np.float64)
    counts_c[:180] = rng.uniform(50.0, 500.0, size=180)
    total_umi_c = float(np.sum(counts_c)) + 50_000.0  # plus unmodeled transcriptome

    # Treatment: identical true biology for genes 0..179, EXCEPT an injected 2x global
    # library-size composition shift (e.g. half of unmodeled transcriptome collapsed so
    # total_umi_t is halved while housekeeping counts stay identical -> raw CPM doubles 2x!).
    counts_t = counts_c.copy()
    # Add 5 genuinely upregulated genes and 5 downregulated genes
    counts_t[0:5] *= 4.0
    counts_t[5:10] *= 0.25
    total_umi_t = total_umi_c * 0.5  # injected 2x CPM shift!

    lfc, sf = pack_etl.compute_emeraldbay_normalized_lfc(
        counts_t,
        total_umi_t,
        n_cells_t=25,
        sum_counts_c=counts_c,
        total_umi_c=total_umi_c,
        n_cells_c=30,
        min_cells=10,
    )
    assert sf == pytest.approx(2.0, rel=0.05)
    # Unchanged housekeeping genes (10..179) must be centered right around 0.0 (NOT +1.0!)
    assert abs(float(np.nanmedian(lfc[10:180]))) < 0.05
    # True biological DEGs retain strong expected polarity
    assert float(np.nanmedian(lfc[0:5])) > 1.5
    assert float(np.nanmedian(lfc[5:10])) < -1.5
    # Unexpressed genes (180..199) are Tara-masked to NaN, NEVER 0.0!
    assert bool(np.all(np.isnan(lfc[180:])))

    # Too few cells (< min_cells=10) -> entire vector must be Tara NaN
    lfc_low, sf_low = pack_etl.compute_emeraldbay_normalized_lfc(
        counts_t,
        total_umi_t,
        n_cells_t=5,
        sum_counts_c=counts_c,
        total_umi_c=total_umi_c,
        n_cells_c=30,
        min_cells=10,
    )
    assert bool(np.all(np.isnan(lfc_low)))
    assert math.isnan(sf_low)


@pytest.mark.skipif(not _HAS_H5PY, reason="h5py optional dependency not installed")
def test_replogle_h5ad_posinf_audit_control_exclusion_and_tara_roundtrip(tmp_path: Path) -> None:
    import h5py

    h5_path = tmp_path / "synthetic_rpe1.h5ad"
    # 5 obs rows:
    #   row 0: non-targeting control (with +inf that should be excluded from targeting matrix)
    #   row 1: core_control=True
    #   row 2: TP53 transcript P1 (+inf on ATF3, finite on CCL2)
    #   row 3: TP53 transcript P2 (finite 2.0 on ATF3, +inf on CCL2) -> partial +inf masked!
    #   row 4: MYC transcript P1 (+inf on ATF3 and CCL2) -> all-transcript +inf into PackBuilder!
    obs_labels = [
        "0_non-targeting_0001_nan",
        "1_CTRL_P1_ENSG00000000001",
        "10_TP53_P1_ENSG00000141510",
        "11_TP53_P2_ENSG00000141510",
        "12_MYC_P1_ENSG00000136997",
    ]
    core_ctrl = np.array([True, True, False, False, False], dtype=np.bool_)
    var_genes = ["ATF3", "CCL2", "TP53", "MYC"]
    var_means = np.array([1.25, 0.0, 12.5, 45.0], dtype=np.float32)

    x_mat = np.array(
        [
            [np.inf, 0.1, 0.2, 0.3],
            [0.0, 0.0, 0.0, 0.0],
            [np.inf, 1.5, -2.0, 0.5],
            [2.0, np.inf, -4.0, 1.5],
            [np.inf, np.inf, 0.4, -3.5],
        ],
        dtype=np.float32,
    )

    with h5py.File(h5_path, "w") as fh:
        fh.create_dataset("X", data=x_mat)
        obs = fh.create_group("obs")
        obs.attrs["_index"] = "gene_transcript"
        obs.create_dataset("gene_transcript", data=np.asarray(obs_labels, dtype="S"))
        obs.create_dataset("core_control", data=core_ctrl)
        var = fh.create_group("var")
        var.attrs["_index"] = "gene_name"
        var.create_dataset("gene_name", data=np.asarray(var_genes, dtype="S"))
        var.create_dataset("mean", data=var_means)

    out_dir = tmp_path / "pack" / "replogle_rpe1" / "0.2.0"
    res = pack_etl.build_replogle_pack_from_h5ad(
        h5ad_path=h5_path,
        pack_id="replogle_rpe1",
        cell_line_name="RPE1",
        output_dir=out_dir,
        expected_md5=None,
    )

    # Non-targeting + core_control excluded; TP53 2 transcripts collapsed to 1 target
    assert res.manifest.n_perturbations == 2
    assert res.manifest.n_genes == 4
    assert res.manifest.license_tier == "commercial_safe"
    # Direct PackBuilder audit captured MYC's 2 all-transcript +inf entries -> NaN
    assert res.manifest.sanitized_nonfinite_audit["n_pos_inf"] == 2
    assert res.manifest.sanitized_nonfinite_audit["affected_genes"] == {"ATF3": 1, "CCL2": 1}
    # Upstream h5ad audit captured all 5 raw +inf entries
    up_audit = res.manifest.extra_metadata["upstream_h5ad_nonfinite_audit"]
    assert up_audit["n_pos_inf"] == 5
    assert up_audit["n_imputed_to_zero"] == 0

    rep = verify_pack_integrity(out_dir, full_sha256=True)
    assert rep.ok

    store = PackStore(max_entries=2, max_memory_mb=128)
    try:
        pack = store.open_dir(out_dir, verify_sha256=True)
        # Rows sorted alphabetically: MYC (0), TP53 (1)
        assert pack.metadata.perturbation_id == ("replogle_rpe1_MYC", "replogle_rpe1_TP53")
        # MYC: ATF3 and CCL2 are strictly NaN (not_measured), NEVER 0.0!
        myc_vals, myc_mask = pack.gene_de_row(0)
        assert not bool(myc_mask[pack.gene_metadata.gene_to_col["ATF3"]])
        assert np.isnan(myc_vals[pack.gene_metadata.gene_to_col["ATF3"]])
        assert not bool(myc_mask[pack.gene_metadata.gene_to_col["CCL2"]])
        # TP53: partial +inf transcript was masked out so finite replicate survived!
        tp53_vals, tp53_mask = pack.gene_de_row(1)
        atf3_col = pack.gene_metadata.gene_to_col["ATF3"]
        tp53_col = pack.gene_metadata.gene_to_col["TP53"]
        assert bool(tp53_mask[atf3_col])
        assert float(tp53_vals[atf3_col]) == pytest.approx(2.0, abs=1e-2)
        assert float(tp53_vals[tp53_col]) == pytest.approx(-3.0, abs=1e-2)
        # Basal: var["mean"] preserved including exact 0.0 on CCL2, expressed_frac is None (Tara!)
        st_ccl2, mean_ccl2, frac_ccl2 = pack.gene_basal("CCL2")
        assert st_ccl2 == "measured"
        assert mean_ccl2 == 0.0
        assert frac_ccl2 is None
    finally:
        store.close_all()

    # Windows mmap closure verification (zero WinError 32)
    shutil.rmtree(out_dir)
    assert not out_dir.exists()


def test_synthetic_pack_roundtrip_with_dedup_cell_line_stats_and_windows_close(
    tmp_path: Path,
) -> None:
    # Include a legacy alias ("P53") + canonical symbol ("TP53") to verify pre-builder dedup
    raw_genes = ["TP53", "P53", "DDIT3", "MKI67", "EGFR"]
    canon_genes, groups, _raw_map = pack_etl.resolve_and_deduplicate_genes(raw_genes)
    assert len(canon_genes) == 4
    assert "TP53" in canon_genes

    raw_de = np.array(
        [
            [2.0, 4.0, 1.5, -2.5, np.nan],
            [np.nan, -1.0, -0.5, 0.8, 1.2],
        ],
        dtype=np.float32,
    )
    dedup_de = pack_etl.collapse_duplicate_gene_columns(raw_de, groups)
    tp53_col = canon_genes.index("TP53")
    # Row 0: mean(2.0, 4.0) = 3.0; Row 1: Tara-masked mean(NaN, -1.0) = -1.0 (NOT -0.5!)
    assert float(dedup_de[0, tp53_col]) == pytest.approx(3.0)
    assert float(dedup_de[1, tp53_col]) == pytest.approx(-1.0)

    basal_mean, basal_frac, basal_mask = pack_etl.compute_log1p_basal_from_medians(
        np.array([120_000.0, 0.0, np.nan, 15.0], dtype=np.float64)
    )
    cl_stats = CellLineStatsLayer(
        cell_lines=("CVCL_0023", "CVCL_0320"),
        perturbation_line_measured=np.array([[True, True], [True, False]], dtype=np.bool_),
        pair_perturbation_idx=np.array([0, 0, 1], dtype=np.int32),
        pair_line_idx=np.array([0, 1, 0], dtype=np.int32),
        pair_de=np.array(
            [
                [3.0, 1.5],
                [2.8, np.nan],
                [-1.0, -0.5],
            ],
            dtype=np.float16,
        ),
        line_gene_indices=np.array([0, 1], dtype=np.int32),
    )
    perts = [
        PackPerturbationInput(
            perturbation_id="tahoe_trametinib_5uM",
            name="Trametinib (5 uM)",
            modality="small_molecule",
            dose_um=5.0,
            moa="MEK inhibitor",
            clinical_phase="FDA Approved (Orange Book)",
            known_targets=("MAP2K1", "MAP2K2"),
            metadata_source="tahoe+fda_orange_book+open_targets",
        ),
        PackPerturbationInput(
            perturbation_id="tahoe_toolx_0.5uM",
            name="ToolX (0.5 uM)",
            modality="small_molecule",
            dose_um=0.5,
            metadata_source="tahoe",
        ),
    ]
    viab_rows = [
        ViabilityRowInput(
            viability_status="measured",
            experimental_source="emeraldbay_5d",
            viability_score=0.12,
            selectivity_index=0.85,
        ),
        ViabilityRowInput(
            viability_status="not_measured",
            experimental_source=None,
            viability_score=None,
            selectivity_index=None,
        ),
    ]
    meta_etl.assert_commercial_safe_metadata(
        perts,
        license_tier="commercial_safe",
        viability_rows=viab_rows,
        upstream_license="CC0-1.0",
        attribution="Tahoe-100M",
    )

    out_dir = tmp_path / "tahoe_synth" / "0.2.0"
    res = PackBuilder().build(
        pack_id="tahoe_synth",
        version="0.2.0",
        output_dir=out_dir,
        gene_de=dedup_de,
        genes=canon_genes,
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="Tahoe-100M synthetic test",
        cell_lines=["CVCL_0023", "CVCL_0320"],
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cl_stats,
        viability_rows=viab_rows,
        gene_namespace="symbol",
    )
    assert res.manifest.n_perturbations == 2
    assert verify_pack_integrity(out_dir, full_sha256=True).ok

    store = PackStore(max_entries=2, max_memory_mb=128)
    try:
        pack = store.open_dir(out_dir, verify_sha256=True)
        assert pack.viability_for_row(0)[0] == "measured"
        assert pack.viability_for_row(1) == ("not_measured", None, None, None)
        assert pack.cell_line_coverage(1) == (1, ("CVCL_0023",))
    finally:
        store.close_all()

    shutil.rmtree(out_dir)
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# 3. THIRD_PARTY_LICENSES.md Audit Gate
# ---------------------------------------------------------------------------


def test_third_party_licenses_md_complete_and_pure_lf() -> None:
    lic_path = _REPO_ROOT / "THIRD_PARTY_LICENSES.md"
    assert lic_path.is_file(), "THIRD_PARTY_LICENSES.md must exist at repository root"
    raw_bytes = lic_path.read_bytes()
    assert b"\r" not in raw_bytes, "THIRD_PARTY_LICENSES.md must use pure LF line endings"
    text = raw_bytes.decode("utf-8")
    low = text.lower()

    # Required commercial_safe datasets, functional collections, IDs, and models
    for token in (
        "tahoe-100m",
        "replogle",
        "emeraldbay",
        "orange book",
        "open targets",
        "hgnc",
        "uniprot",
        "hallmark",
        "reactome",
        "wikipathways",
        "progeny",
        "cellgemma",
    ):
        assert token in low, f"THIRD_PARTY_LICENSES.md missing required attribution for {token!r}"

    # Blocking Broad Institute April 2, 2026 PRISM 24Q2 non-commercial terms + exclusions
    assert "prism" in low and "april 2" in low and "2026" in low, (
        "THIRD_PARTY_LICENSES.md must explicitly document Broad Institute "
        "April 2, 2026 PRISM 24Q2 terms"
    )
    for excluded in (
        "broad",
        "parse",
        "collectri",
        "alphafold kinome",
        "chembl",
    ):
        assert excluded in low, (
            f"THIRD_PARTY_LICENSES.md must explicitly document exclusion/tier of {excluded!r}"
        )


def test_emeraldbay_basal_masks_unmapped_vocab_genes_and_deduplicates_alias_tokens() -> None:
    """Regression for BLOCK-1 (Tara unmapped genes != 0.0) & WARN-2 (per-cell alias dedup)."""
    import pyarrow as pa

    # 4 canonical vocab genes: genes 0..2 mapped in assay (gene 0 has 2 alias tokens 3 & 4!),
    # gene 3 is NOT present in token_to_vocab (must stay NaN / basal_measured_mask=False).
    g_len = 4
    token_to_vocab = np.array([-1, -1, -1, 0, 0, 1, 2], dtype=np.int32)
    is_real_gene_token = np.array([False, False, False, True, True, True, True], dtype=np.bool_)
    vocab_measured = np.zeros(g_len, dtype=np.bool_)
    vocab_measured[token_to_vocab[token_to_vocab >= 0]] = True
    assert vocab_measured.tolist() == [True, True, True, False]

    # 2 DMSO_TF cells: cell 0 expresses BOTH alias tokens 3 & 4 (both map to vocab 0);
    # cell 1 has invalid cell line ("UNKNOWN_LINE") and must NOT increment dmso_expr_cells.
    tbl = pa.table(
        {
            "genes": [[3, 4, 5], [3, 5]],
            "expressions": [[2.0, 3.0, 1.0], [5.0, 5.0]],
            "drugname_drugconc": ["[('DMSO_TF', 0.0, 'uM')]", "[('DMSO_TF', 0.0, 'uM')]"],
            "cell_line": ["CVCL_0023", "UNKNOWN_LINE"],
        }
    )
    sum_counts = np.zeros((1, 1, g_len), dtype=np.float32)
    total_umi = np.zeros((1, 1), dtype=np.float64)
    n_cells = np.zeros((1, 1), dtype=np.int64)
    dmso_expr_cells = np.zeros(g_len, dtype=np.int64)

    added, _stats = pack_etl._accumulate_emeraldbay_shard(
        tbl,
        cond_to_idx={"[('DMSO_TF', 0.0, 'uM')]": 0},
        line_to_idx={"CVCL_0023": 0},
        dmso_tf_idx=0,
        token_to_vocab=token_to_vocab,
        is_real_gene_token=is_real_gene_token,
        sum_counts=sum_counts,
        total_umi=total_umi,
        n_cells=n_cells,
        dmso_expr_cells=dmso_expr_cells,
    )
    assert added == 1
    # Cell 0 expressed both alias tokens 3 & 4 -> counted ONCE (not 2!), gene 2 expressed 0 times
    assert dmso_expr_cells.tolist() == [1, 1, 0, 0]

    # Mask unmapped gene 3 strictly to NaN before basal_expr computation
    line_cpm = (sum_counts[0, 0].astype(np.float64) / float(total_umi[0, 0])) * 1e6
    line_cpm[~vocab_measured] = np.nan
    basal_mean, _unused, basal_mask = pack_etl.compute_log1p_basal_from_medians(
        line_cpm[None, :]
    )
    assert basal_mask.tolist() == [True, True, True, False]
    assert float(basal_mean[2]) == 0.0  # genuinely measured zero expression
    assert np.isnan(basal_mean[3])  # strictly Tara not_measured, NEVER 0.0


def test_emeraldbay_viability_uses_nearest_dose_without_cross_dose_pooling(tmp_path: Path) -> None:
    """Regression for WARN-1: cytotoxic high dose must NOT be diluted by inactive nanomolar dose."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for i in range(20):
        cl = f"CVCL_{i:04d}"
        # Inactive at 0.005 uM (growth_rate ~ +0.1), pan-cytotoxic at 5.0 uM (growth_rate ~ -2.0)
        rows.append(
            {
                "cell_line": cl,
                "condition": "[('Gemcitabine', 0.005, 'uM')]",
                "growth_rate": 0.1,
            }
        )
        rows.append(
            {
                "cell_line": cl,
                "condition": "[('Gemcitabine', 5.0, 'uM')]",
                "growth_rate": -2.0,
            }
        )
    ss_path = tmp_path / "summary_statistics.parquet"
    pq.write_table(pa.Table.from_pylist(rows), ss_path)

    _by_cond, by_name, by_ik14 = meta_etl.load_emeraldbay_viability_tables(ss_path)
    viab_rows = meta_etl.build_tahoe_viability_rows(
        ["Gemcitabine", "Gemcitabine"],
        {},
        emeraldbay_by_name=by_name,
        emeraldbay_by_ik14=by_ik14,
        perturbation_doses=[0.05, 5.0],
    )
    # 0.05 uM matches 0.005 uM (non-toxic); 5.0 uM matches 5.0 uM (pan-cytotoxic, pan_toxicity=2.0)
    assert viab_rows[0].viability_status == "measured"
    assert viab_rows[0].viability_score == pytest.approx(0.0, abs=1e-6)
    assert viab_rows[1].viability_status == "measured"
    assert viab_rows[1].viability_score == pytest.approx(2.0, abs=1e-6)
    assert viab_rows[1].selectivity_index == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. Optional Live Compiled Pack Verification (Skipped When Packs Not Built Yet)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pack_id", list(pack_etl.ALL_PACK_IDS))
def test_live_compiled_v2_pack_integrity_when_present(pack_id: str) -> None:
    pack_dir = _LIVE_PACK_ROOT / pack_id / pack_etl.PACK_VERSION
    if not (pack_dir / "manifest.json").is_file():
        pytest.skip(f"Live compiled pack not present yet: {pack_dir}")

    report = verify_pack_integrity(pack_dir, full_sha256=True)
    assert report.ok, f"Integrity mismatches for {pack_id}: {report.mismatches}"

    store = PackStore(max_entries=2, max_memory_mb=640)
    try:
        pack = store.open_dir(pack_dir, verify_sha256=True, allow_non_commercial=False)
        assert pack.license_tier == "commercial_safe"
        assert pack.evidence_tier == "experimental_direct"
        m, g = pack.n_perturbations, pack.n_genes
        assert m >= 1 and g >= 1
        if pack_id == "replogle_rpe1":
            assert pack.manifest is not None
            up_audit = pack.manifest.extra_metadata.get("upstream_h5ad_nonfinite_audit", {})
            assert up_audit.get("n_pos_inf") == 253
            assert up_audit.get("n_imputed_to_zero") == 0
        if pack_id == "emeraldbay":
            # BLOCK-1 Tara regression: unmapped vocab genes (e.g. CD300H) must be not_measured
            assert pack.gene_basal("CD300H") == ("not_measured", None, None)
            assert int(pack.basal_expr.basal_measured_mask.sum()) < pack.n_genes
        if pack_id == "tahoe_100m_full":
            # WARN-3 regression: Trametinib must match FDA Orange Book solvate entry
            tram_idx = next(
                i for i, nm in enumerate(pack.metadata.name) if nm.lower().startswith("trametinib")
            )
            assert pack.metadata.clinical_phase[tram_idx] == "FDA Approved (Orange Book)"
    finally:
        store.close_all()
