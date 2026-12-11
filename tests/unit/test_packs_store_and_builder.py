"""Unit tests for PackBuilder, LoadedPack, PackStore LRU, Tara rule, and Windows mmap closure."""

from __future__ import annotations

import ast
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sparse

from phenocel.ids.bridge import get_default_id_bridge
from phenocel.io.types import LoadedDETable, NonFiniteAudit
from phenocel.packs.builder import PackBuilder
from phenocel.packs.manifest import (
    PackCoverageError,
    PackError,
    PackIntegrityError,
    PackLicenseError,
    verify_pack_integrity,
)
from phenocel.packs.store import LoadedPack, PackStore
from phenocel.packs.types import (
    CellLineStatsLayer,
    NullBuilderHookResult,
    PackPerturbationInput,
    PathwayActivityHookResult,
    SzalaiHookResult,
    ViabilityRowInput,
)
from phenocel.schemas import IdMappingReport, Modality


def _sample_perturbations(prefix: str = "PERT") -> list[PackPerturbationInput]:
    return [
        PackPerturbationInput(
            perturbation_id=f"{prefix}_001",
            name="Erlotinib",
            modality="small_molecule",
            dose_um=0.5,
            cell_line_scope="A549",
            smiles_canonical="COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
            inchikey="AAKJLRODVIANHQ-UHFFFAOYSA-N",
            moa="EGFR inhibitor",
            clinical_phase="Launched",
            known_targets=("EGFR",),
            metadata_source="open_targets",
        ),
        PackPerturbationInput(
            perturbation_id=f"{prefix}_002",
            name="Trametinib",
            modality="small_molecule",
            dose_um=5.0,
            cell_line_scope="A549",
            moa="MEK inhibitor",
            clinical_phase="Launched",
            known_targets=("MAP2K1", "MAP2K2"),
            metadata_source="open_targets",
        ),
        PackPerturbationInput(
            perturbation_id=f"{prefix}_003",
            name="EMPTY_ROW",
            modality="crispr_knockdown",
            dose_um=None,
            cell_line_scope="K562",
            metadata_source="replogle",
        ),
    ]


def _make_full_pack(
    out_dir: Path,
    *,
    pack_id: str = "demo_pack",
    version: str = "2.0.0",
    license_tier: str = "commercial_safe",
    include_optional: bool = True,
) -> Path:
    genes = ["EGFR", "TP53", "BRAF", "CD274", "MAP2K1"]
    # Row 0: partial NaN + measured 0.0 -> L2 norm over [3.0, 4.0, 0.0] = 5.0
    # Row 1: +inf, -inf, float16 overflow (100000.0) -> reclassified to NaN
    # Row 2: ALL NaN -> n_genes_measured == 0, l2_offtarget_norm == NaN (NEVER 0.0!)
    de = np.array(
        [
            [3.0, 4.0, 0.0, np.nan, np.nan],
            [1.5, np.inf, -np.inf, 100000.0, -2.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    basal_mean = np.array([2.5, 0.0, np.nan, 1.25, 0.75], dtype=np.float32)
    basal_frac = np.array([0.8, 0.0, np.nan, 0.4, 0.5], dtype=np.float32)
    basal_mask = np.array([True, True, False, True, True], dtype=np.bool_)

    cell_line_stats: CellLineStatsLayer | None = None
    viability_rows: list[ViabilityRowInput] | None = None
    stage1_ranks: sparse.csr_matrix | None = None
    szalai_hook: Any = None
    null_hook: Any = None
    pw_hook: Any = None

    if include_optional:
        pert_line_measured = np.array(
            [
                [True, True],
                [True, False],
                [False, False],
            ],
            dtype=np.bool_,
        )
        pair_p = np.array([0, 0, 1], dtype=np.int32)
        pair_l = np.array([0, 1, 0], dtype=np.int32)
        pair_de = np.array(
            [
                [3.0, 4.0, 0.0],
                [2.5, np.nan, -0.5],
                [1.5, 0.0, -2.0],
            ],
            dtype=np.float16,
        )
        line_gene_indices = np.array([0, 1, 4], dtype=np.int32)
        cell_line_stats = CellLineStatsLayer(
            cell_lines=("A549", "K562"),
            perturbation_line_measured=pert_line_measured,
            pair_perturbation_idx=pair_p,
            pair_line_idx=pair_l,
            pair_de=pair_de,
            line_gene_indices=line_gene_indices,
        )

        viability_rows = [
            ViabilityRowInput(
                viability_status="measured",
                experimental_source="emeraldbay_5d",
                viability_score=0.82,
                selectivity_index=0.65,
            ),
            ViabilityRowInput(
                viability_status="measured",
                experimental_source="depmap_prism",
                viability_score=0.31,
                selectivity_index=None,
            ),
            ViabilityRowInput(viability_status="not_measured"),
        ]

        stage1_ranks = sparse.csr_matrix(
            np.array(
                [
                    [1.0, -0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, -1.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )
        )

        def _szalai(
            mat: np.ndarray[Any, np.dtype[np.float32]],
            _genes: tuple[str, ...],
            _mods: tuple[Modality, ...],
        ) -> SzalaiHookResult:
            n = mat.shape[0]
            return SzalaiHookResult(
                acute_stress_z=np.array([0.4, 2.8, np.nan][:n], dtype=np.float32),
                prolif_arrest_z=np.array([-0.2, 1.9, np.nan][:n], dtype=np.float32),
                szalai_panel={"panel": "decoupled_v2", "n_genes_present": 5},
            )

        def _null(
            mat: np.ndarray[Any, np.dtype[np.float32]],
            _mods: tuple[Modality, ...],
        ) -> NullBuilderHookResult:
            n = mat.shape[0]
            q_grid = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            q_wxsum = np.tile(np.array([-2.0, 0.0, 2.0], dtype=np.float32), (n, 1))
            prom = np.array([0.1, 0.4, 0.0][:n], dtype=np.float32)
            return NullBuilderHookResult(
                arrays={
                    "quantile_grid": q_grid,
                    "background_n": np.asarray(n, dtype=np.int64),
                    "row_count": np.asarray(n, dtype=np.int64),
                    "q_wxsum": q_wxsum,
                    "promiscuity_wxsum": prom,
                    "theta95_wxsum": np.asarray(1.85, dtype=np.float64),
                },
                promiscuity_score=prom,
                null_config={"method": "mono_modality_empirical", "q_size": 3},
            )

        def _pathway(
            mat: np.ndarray[Any, np.dtype[np.float32]],
            _genes: tuple[str, ...],
        ) -> PathwayActivityHookResult:
            n = mat.shape[0]
            scores = np.array(
                [
                    [1.25, -0.75],
                    [np.inf, 0.0],
                    [np.nan, np.nan],
                ][:n],
                dtype=np.float16,
            )
            return PathwayActivityHookResult(
                pathway_ids=("HALLMARK_MAPK", "HALLMARK_P53"),
                scores=scores,
                metadata={"method": "ulm", "collection": "msigdb_hallmark_cc_by"},
            )

        szalai_hook = _szalai
        null_hook = _null
        pw_hook = _pathway

    builder = PackBuilder(id_bridge=get_default_id_bridge())
    res = builder.build(
        pack_id=pack_id,
        version=version,
        output_dir=out_dir,
        gene_de=de,
        genes=genes,
        perturbations=_sample_perturbations(),
        evidence_tier="experimental_direct",
        license_tier=license_tier,  # type: ignore[arg-type]
        upstream_license="CC-BY-4.0",
        attribution="PhenoCel unit test pack",
        gene_de_dtype="float16",
        cell_lines=["A549", "K562"],
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cell_line_stats,
        viability_rows=viability_rows,
        stage1_ranks=stage1_ranks,
        szalai_hook=szalai_hook,
        null_builder_hook=null_hook,
        pathway_activity_hook=pw_hook,
    )
    assert res.pack_dir == out_dir
    return out_dir


def test_pack_builder_and_loaded_pack_full_roundtrip_tara(tmp_path: Path) -> None:
    pack_dir = _make_full_pack(tmp_path / "demo_pack")

    # Verify strict SHA-256 integrity report
    report = verify_pack_integrity(pack_dir, full_sha256=True)
    assert report.ok, report.mismatches

    with LoadedPack.from_dir(pack_dir, verify_sha256=True) as pack:
        assert pack.pack_id == "demo_pack"
        assert pack.version == "2.0.0"
        assert pack.format_version == "2.0"
        assert pack.evidence_tier == "experimental_direct"
        assert pack.license_tier == "commercial_safe"
        assert pack.manifest is not None
        assert pack.n_perturbations == 3
        assert pack.n_genes == 5
        assert pack.cell_lines == ("A549", "K562")
        assert pack.doses_um == (0.5, 5.0)
        assert set(pack.layers_available) == {
            "gene_de",
            "cell_line_stats",
            "pathway_activity",
            "phenotype_viability",
            "stage1_ranks",
        }

        # Non-finite + float16 overflow audit (Ajuste #1)
        audit = pack.manifest.sanitized_nonfinite_audit
        assert audit["n_total_entries"] == 15
        assert audit["n_nan"] == 7
        assert audit["n_pos_inf"] == 1
        assert audit["n_neg_inf"] == 1
        assert audit["n_float16_overflow"] == 1
        assert audit["n_reclassified_to_not_measured"] == 3
        assert audit["affected_genes"] == {"TP53": 1, "BRAF": 1, "CD274": 1}

        # Tara: gene_de_row preserves NaN vs measured 0.0
        row0, mask0 = pack.gene_de_row(0)
        assert mask0.tolist() == [True, True, True, False, False]
        assert float(row0[2]) == 0.0
        assert math.isnan(float(row0[3]))

        row1, mask1 = pack.gene_de_row(1)
        assert mask1.tolist() == [True, False, False, False, True]
        assert not np.any(np.isinf(row1))

        row2, mask2 = pack.gene_de_row(2)
        assert mask2.tolist() == [False, False, False, False, False]
        assert np.all(np.isnan(row2))

        # Tara: l2_offtarget_norm over measured finite entries ONLY (never 0.0 for all-NaN row)
        assert pack.metadata.n_genes_measured.tolist() == [3, 2, 0]
        assert math.isclose(float(pack.metadata.l2_offtarget_norm[0]), 5.0, rel_tol=1e-3)
        assert math.isclose(
            float(pack.metadata.l2_offtarget_norm[1]), math.hypot(1.5, -2.0), rel_tol=1e-3
        )
        assert math.isnan(float(pack.metadata.l2_offtarget_norm[2]))

        # Tara: gene_de_column preserves NaN and rejects unknown gene
        egfr_col, egfr_mask = pack.gene_de_column("EGFR")
        assert egfr_mask.tolist() == [True, True, False]
        assert math.isclose(float(egfr_col[0]), 3.0, rel_tol=1e-3)
        assert math.isnan(float(egfr_col[2]))
        with pytest.raises(PackCoverageError):
            pack.gene_de_column("NONEXISTENT_GENE")

        # Tara: basal expression distinguishes measured 0.0 from not_measured
        assert pack.gene_basal("EGFR")[0] == "measured"
        assert pack.gene_basal("TP53") == ("measured", 0.0, 0.0)
        assert pack.gene_basal("BRAF") == ("not_measured", None, None)
        assert pack.gene_basal("UNKNOWN_GENE") == ("not_measured", None, None)

        # IdBridge enrichment in gene_metadata
        assert pack.gene_metadata.kinase_family[0] == "tyrosine"  # EGFR
        assert pack.gene_metadata.kinase_family[2] == "ser_thr"  # BRAF
        assert len(pack.gene_metadata.uniprot_ids[0]) >= 1

        # Tara: CellLineStatsLayer compact pairs & coverage
        assert pack.metadata.n_lines_measured.tolist() == [2, 1, 0]
        assert pack.cell_line_coverage(0) == (2, ("A549", "K562"))
        assert pack.cell_line_coverage(1) == (1, ("A549",))
        assert pack.cell_line_coverage(2) == (0, ())
        cl = pack.cell_line_stats
        assert cl is not None
        pair_0_1 = cl.pair_de_for(0, 1)
        assert pair_0_1 is not None
        vals_01, mask_01 = pair_0_1
        assert mask_01.tolist() == [True, False, True]
        assert math.isnan(float(vals_01[1]))
        assert cl.pair_de_for(1, 1) is None  # unmeasured pair -> None, never 0.0

        # Tara: viability layer
        assert pack.viability_for_row(0) == ("measured", "emeraldbay_5d", 0.82, 0.65)
        assert pack.viability_for_row(1) == ("measured", "depmap_prism", 0.31, None)
        assert pack.viability_for_row(2) == ("not_measured", None, None, None)

        # Hooks round-trip: Szalai, Null, PathwayActivity, Stage 1
        assert math.isclose(float(pack.metadata.szalai_acute_stress_z[1]), 2.8, rel_tol=1e-4)
        assert math.isnan(float(pack.metadata.szalai_acute_stress_z[2]))
        assert pack.null_quantiles("wxsum").shape == (3, 3)
        assert math.isclose(pack.null_theta95("wxsum"), 1.85, rel_tol=1e-6)
        assert pack.null_promiscuity("wxsum").shape == (3,)
        pw = pack.pathway_activity
        assert pw is not None
        assert pw.pathway_ids == ("HALLMARK_MAPK", "HALLMARK_P53")
        pw_row1, pw_mask1 = pw.row_activities(1)
        assert pw_mask1.tolist() == [False, True]  # +inf sanitized to NaN; 0.0 preserved
        assert float(pw_row1[1]) == 0.0
        cols_s1, vals_s1 = pack.stage1_row(0)
        assert cols_s1.tolist() == [0, 1]
        assert np.allclose(vals_s1, [1.0, -0.5])

        # Zero silent substitution guards
        pack.require_cell_line("A549")
        pack.require_dose(0.5)
        pack.require_layer("pathway_activity")
        with pytest.raises(PackCoverageError, match="Available cell_lines"):
            pack.require_cell_line("HEPG2")
        with pytest.raises(PackCoverageError, match="Available doses_um"):
            pack.require_dose(10.0)
        with pytest.raises(PackCoverageError, match="Available layers"):
            pack.require_layer("nonexistent_layer")

        # PackSummary export
        summary = pack.to_summary()
        assert summary.pack_id == "demo_pack"
        assert summary.installed_locally is True
        assert summary.manifest_sha256 is not None

    # Windows mmap release verification: rmtree MUST succeed after close() with zero WinError 32
    shutil.rmtree(pack_dir)
    assert not pack_dir.exists()


def test_pack_builder_rejects_duplicate_canonical_hgnc_symbol(tmp_path: Path) -> None:
    builder = PackBuilder(id_bridge=get_default_id_bridge())
    de = np.array([[1.0, 2.0]], dtype=np.float32)
    perts = [PackPerturbationInput(perturbation_id="P1", name="Drug1")]
    # PDL1 is a known alias of CD274 -> must raise PackError, never silently overwrite!
    with pytest.raises(PackError, match="Duplicate canonical HGNC symbol 'CD274'"):
        builder.build(
            pack_id="dup_gene_pack",
            version="1.0.0",
            output_dir=tmp_path / "dup",
            gene_de=de,
            genes=["CD274", "PDL1"],
            perturbations=perts,
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="unit test",
        )


def test_pack_builder_atomic_manifest_on_hook_failure_and_overwrite_guard(tmp_path: Path) -> None:
    builder = PackBuilder(id_bridge=get_default_id_bridge())
    de = np.array([[0.0, 0.0]], dtype=np.float32)
    perts = [PackPerturbationInput(perturbation_id="P1", name="ZeroMeasured")]
    out_dir = tmp_path / "atomic_fail"

    def _boom(
        _mat: np.ndarray[Any, np.dtype[np.float32]],
        _genes: tuple[str, ...],
        _mods: tuple[Modality, ...],
    ) -> SzalaiHookResult:
        raise RuntimeError("simulated hook failure")

    with pytest.raises(RuntimeError, match="simulated hook failure"):
        builder.build(
            pack_id="atomic_pack",
            version="1.0.0",
            output_dir=out_dir,
            gene_de=de,
            genes=["EGFR", "TP53"],
            perturbations=perts,
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="unit test",
            szalai_hook=_boom,
        )
    assert not (out_dir / "manifest.json").exists()

    # Build succeeds without failing hook, and measured all-zero row has l2_offtarget_norm == 0.0
    builder.build(
        pack_id="atomic_pack",
        version="1.0.0",
        output_dir=out_dir,
        gene_de=de,
        genes=["EGFR", "TP53"],
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution="unit test",
    )
    with LoadedPack.from_dir(out_dir) as pack:
        assert pack.metadata.n_genes_measured.tolist() == [2]
        assert float(pack.metadata.l2_offtarget_norm[0]) == 0.0

    # overwrite=False must reject existing finalized pack
    with pytest.raises(PackError, match="overwrite=True"):
        builder.build(
            pack_id="atomic_pack",
            version="1.0.0",
            output_dir=out_dir,
            gene_de=de,
            genes=["EGFR", "TP53"],
            perturbations=perts,
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC-BY-4.0",
            attribution="unit test",
            overwrite=False,
        )


def test_pack_builder_from_de_table_and_h5ad_protocols(tmp_path: Path) -> None:
    builder = PackBuilder(id_bridge=get_default_id_bridge())
    lfc = np.array([[1.2, np.nan], [0.0, -0.8]], dtype=np.float32)
    mask = np.array([[True, False], [True, True]], dtype=np.bool_)
    de_table = LoadedDETable(
        source_format="deseq2",
        perturbation_column="perturbation",
        perturbations=("DRUG_A", "DRUG_B"),
        genes=("EGFR", "TP53"),
        lfc_matrix=lfc,
        stat_matrix=None,
        padj_matrix=None,
        measured_mask=mask,
        id_mapping_report=IdMappingReport(
            input_namespace="symbol", n_input=2, n_resolved_exact=2
        ),
        nonfinite_audit=NonFiniteAudit(
            n_total_entries=4,
            n_nan=1,
            n_pos_inf=0,
            n_neg_inf=0,
            n_reclassified_to_not_measured=0,
            affected_genes={},
        ),
        warnings=(),
    )
    de_dir = tmp_path / "from_de"
    builder.build_from_de_table(
        de_table,
        pack_id="from_de_pack",
        version="1.0.0",
        output_dir=de_dir,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="unit test",
    )
    with LoadedPack.from_dir(de_dir, verify_sha256=True) as pack:
        assert pack.metadata.perturbation_id == ("DRUG_A", "DRUG_B")
        row0, m0 = pack.gene_de_row(0)
        assert m0.tolist() == [True, False]
        assert math.isnan(float(row0[1]))

    @dataclass(frozen=True)
    class _DuckH5AD:
        obs_names: tuple[str, ...]
        var_genes: tuple[str, ...]
        matrix: np.ndarray[Any, np.dtype[np.float32]]
        measured_mask: np.ndarray[Any, np.dtype[np.bool_]]
        obs_columns: dict[str, list[Any]]

    h5ad_obj = _DuckH5AD(
        obs_names=("OBS_1", "OBS_2"),
        var_genes=("EGFR", "BRAF"),
        matrix=lfc,
        measured_mask=mask,
        obs_columns={
            "name": ["Gefitinib", "Vemurafenib"],
            "modality": ["small_molecule", "small_molecule"],
            "dose_um": [1.0, 2.5],
            "cell_line": ["A549", "A375"],
        },
    )
    h5_dir = tmp_path / "from_h5ad"
    builder.build_from_h5ad(
        h5ad_obj,
        pack_id="from_h5ad_pack",
        version="1.0.0",
        output_dir=h5_dir,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="unit test",
    )
    with LoadedPack.from_dir(h5_dir, verify_sha256=True) as pack:
        assert pack.metadata.name == ("Gefitinib", "Vemurafenib")
        assert pack.doses_um == (1.0, 2.5)
        assert pack.cell_lines == ("A549", "A375")


def test_pack_store_lru_eviction_lifecycle_and_windows_rmtree(tmp_path: Path) -> None:
    dir1 = _make_full_pack(tmp_path / "p1", pack_id="pack_one", version="1.0.0")
    dir2 = _make_full_pack(tmp_path / "p2", pack_id="pack_two", version="1.0.0")
    dir3 = _make_full_pack(tmp_path / "p3", pack_id="pack_three", version="1.0.0")

    # 1) Eviction by max_entries=2 + lifecycle enforcement on EVERY accessor (Ajuste #4)
    with PackStore(max_entries=2, max_memory_mb=512.0) as store:
        p1 = store.open_dir(dir1)
        p2 = store.open_dir(dir2)
        assert store.cached_keys() == (("pack_one", "1.0.0"), ("pack_two", "1.0.0"))
        # Touch p1 so p2 becomes LRU
        assert store.open_dir(dir1) is p1
        assert store.cached_keys() == (("pack_two", "1.0.0"), ("pack_one", "1.0.0"))
        # Opening p3 must evict and immediately close p2
        p3 = store.open_dir(dir3)
        assert not p1.is_closed
        assert not p3.is_closed
        assert p2.is_closed
        assert store.cached_keys() == (("pack_one", "1.0.0"), ("pack_three", "1.0.0"))

        # Every accessor on evicted/closed pack MUST raise PackError("... is closed")
        closed_calls: list[Any] = [
            lambda: p2.gene_de,
            lambda: p2.gene_de_row(0),
            lambda: p2.gene_de_column("EGFR"),
            lambda: p2.gene_basal("EGFR"),
            lambda: p2.cell_line_stats,
            lambda: p2.cell_line_coverage(0),
            lambda: p2.pathway_activity,
            lambda: p2.viability,
            lambda: p2.viability_for_row(0),
            lambda: p2.stage1_csc,
            lambda: p2.null_quantiles("wxsum"),
            lambda: p2.null_promiscuity("wxsum"),
            lambda: p2.null_theta95("wxsum"),
            lambda: p2.require_cell_line("A549"),
            lambda: p2.require_dose(0.5),
            lambda: p2.require_layer("gene_de"),
            lambda: p2.row_of("PERT_001"),
        ]
        for fn in closed_calls:
            with pytest.raises(PackError, match="is closed"):
                fn()

        # Windows mmap handle check: evicted dir2 MUST be removable immediately!
        shutil.rmtree(dir2)
        assert not dir2.exists()

    # After PackStore.__exit__, dir1 and dir3 must also be closed and removable on Windows!
    assert p1.is_closed
    assert p3.is_closed
    shutil.rmtree(dir1)
    shutil.rmtree(dir3)
    assert not dir1.exists() and not dir3.exists()


def test_pack_store_memory_budget_eviction_and_license_gate_on_cache_hit(tmp_path: Path) -> None:
    dir_a = _make_full_pack(tmp_path / "pa", pack_id="pack_a", version="1.0.0")
    dir_b = _make_full_pack(tmp_path / "pb", pack_id="pack_b", version="1.0.0")
    dir_nc = _make_full_pack(
        tmp_path / "pnc",
        pack_id="pack_nc",
        version="1.0.0",
        license_tier="academic_nc",
    )

    with LoadedPack.from_dir(dir_a) as probe:
        one_pack_bytes = probe.memory_footprint_bytes()["in_memory_total_bytes"]
    assert one_pack_bytes > 0

    # Budget holds 1 pack comfortably, but 2 packs exceed budget -> oldest evicted!
    budget_mb = (one_pack_bytes * 1.4) / (1024.0 * 1024.0)
    with PackStore(max_entries=10, max_memory_mb=budget_mb) as store:
        pa_handle = store.open_dir(dir_a)
        assert store.cached_keys() == (("pack_a", "1.0.0"),)
        assert store.cached_memory_bytes() == one_pack_bytes

        pb_handle = store.open_dir(dir_b)
        assert pa_handle.is_closed
        assert not pb_handle.is_closed
        assert store.cached_keys() == (("pack_b", "1.0.0"),)

        # License gate on academic_nc: blocked when False, allowed when True, STILL blocked on hit!
        with pytest.raises(PackLicenseError):
            store.open_dir(dir_nc, allow_non_commercial=False)
        nc_handle = store.open_dir(dir_nc, allow_non_commercial=True)
        assert not nc_handle.is_closed
        with pytest.raises(PackLicenseError):
            store.open_dir(dir_nc, allow_non_commercial=False)

    # Mock PackRegistryProtocol load() path
    class _MockRegistry:
        def ensure_local(
            self,
            pack_id: str,
            *,
            version: str | None = None,
            allow_non_commercial: bool = False,
            verify_sha256: bool = False,
        ) -> Path:
            assert pack_id == "pack_a"
            return dir_a

    with PackStore(registry=_MockRegistry(), max_entries=2) as store:
        loaded = store.load("pack_a", version="1.0.0")
        assert loaded.pack_id == "pack_a"
        assert store.evict("pack_a", "1.0.0") is True
        assert store.evict("pack_a", "1.0.0") is False
        assert loaded.is_closed


def test_pack_builder_viability_tara_validation_and_corrupt_pack_cleanup(tmp_path: Path) -> None:
    builder = PackBuilder(id_bridge=get_default_id_bridge())
    de = np.array([[1.0, 2.0]], dtype=np.float32)
    perts = [PackPerturbationInput(perturbation_id="P1", name="Drug1")]

    # Tara violation: not_measured with viability_score != None must fail
    with pytest.raises(PackError, match="Tara violation"):
        builder.build(
            pack_id="bad_viab",
            version="1.0.0",
            output_dir=tmp_path / "bad_viab",
            gene_de=de,
            genes=["EGFR", "TP53"],
            perturbations=perts,
            evidence_tier="experimental_direct",
            license_tier="commercial_safe",
            upstream_license="CC0-1.0",
            attribution="unit test",
            viability_rows=[
                ViabilityRowInput(viability_status="not_measured", viability_score=0.0)
            ],
        )

    # Corrupt file detection triggers PackIntegrityError and releases mmap cleanly on Windows
    pack_dir = _make_full_pack(tmp_path / "corrupt_pack", include_optional=False)
    gene_de_path = pack_dir / "layers" / "gene_de.npy"
    raw_bytes = bytearray(gene_de_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    gene_de_path.write_bytes(bytes(raw_bytes))

    with pytest.raises(PackIntegrityError):
        LoadedPack.from_dir(pack_dir, verify_sha256=True)

    shutil.rmtree(pack_dir)
    assert not pack_dir.exists()


def test_pack_builder_float32_overflow_guard_and_loaded_pack_inf_to_nan(tmp_path: Path) -> None:
    """WARN-3: float32 overflow reclassified to NaN in builder; inf in .npy normalized to NaN."""
    builder = PackBuilder(id_bridge=get_default_id_bridge())
    de_f64 = np.array([[1e300, -1e300, 0.0, 2.5]], dtype=np.float64)
    perts = [PackPerturbationInput(perturbation_id="P_OVF", name="OverflowTest")]
    out_dir = tmp_path / "f32_overflow_pack"

    res = builder.build(
        pack_id="f32_overflow_pack",
        version="1.0.0",
        output_dir=out_dir,
        gene_de=de_f64,
        genes=["EGFR", "TP53", "BRAF", "MTOR"],
        perturbations=perts,
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC0-1.0",
        attribution="unit test",
        gene_de_dtype="float32",
    )
    audit = res.manifest.sanitized_nonfinite_audit
    assert audit["n_float32_overflow"] == 2
    assert audit["n_reclassified_to_not_measured"] == 2
    assert audit["affected_genes"] == {"EGFR": 1, "TP53": 1}

    with LoadedPack.from_dir(out_dir, verify_sha256=True) as pack:
        row, mask = pack.gene_de_row(0)
        assert mask.tolist() == [False, False, True, True]
        assert np.all(np.isnan(row[~mask]))
        assert float(row[2]) == 0.0
        assert float(row[3]) == pytest.approx(2.5)
        assert pack.metadata.n_genes_measured.tolist() == [2]
        assert float(pack.metadata.l2_offtarget_norm[0]) == pytest.approx(2.5)

    # Also verify LoadedPack.gene_de_row / gene_de_column sanitize +/-inf on disk to NaN (Tara)
    raw_inf_mat = np.array([[np.inf, -np.inf, 0.0, 1.5]], dtype=np.float32)
    np.save(out_dir / "layers" / "gene_de.npy", raw_inf_mat)
    with LoadedPack.from_dir(out_dir, verify_sha256=False) as pack_inf:
        row_inf, mask_inf = pack_inf.gene_de_row(0)
        assert mask_inf.tolist() == [False, False, True, True]
        assert not np.any(np.isinf(row_inf))
        assert np.all(np.isnan(row_inf[~mask_inf]))

        col_inf, col_mask = pack_inf.gene_de_column("EGFR")
        assert col_mask.tolist() == [False]
        assert not np.any(np.isinf(col_inf))
        assert np.isnan(float(col_inf[0]))

    shutil.rmtree(out_dir)


def test_packs_modules_obey_strict_dag_and_zero_forbidden_imports() -> None:
    forbidden = {
        "phenocel.io",
        "phenocel.index",
        "phenocel.functional",
        "phenocel.scoring",
        "phenocel.predictors",
        "phenocel.inference",
        "phenocel.mcp",
        "phenocel.sdk",
        "phenocel.cli",
        "torch",
        "transformers",
        "duckdb",
        "scanpy",
        "anndata",
        "pandas",
        "fastmcp",
        "modal",
        "rdkit",
    }
    packs_root = Path("src/phenocel/packs")
    for py_file in (
        packs_root / "store.py",
        packs_root / "builder.py",
        packs_root / "v01_compat.py",
    ):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert alias.name != bad and not alias.name.startswith(f"{bad}."), (
                            f"Forbidden import {alias.name!r} in {py_file}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert node.module != bad and not node.module.startswith(f"{bad}."), (
                        f"Forbidden import-from {node.module!r} in {py_file}"
                    )
