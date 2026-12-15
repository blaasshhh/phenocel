"""Comprehensive unit tests for PhenoCel v0.2 Python SDK (``phenocel.sdk``).

Covers:
- Hard Air-Gapped 0-Socket end-to-end test (Ajuste #4 — BLOCKING)
- Opt-in external enrichment offline degradation + mocked ``respx`` privacy notice
- Ergonomic ``.to_arrow()`` and strictly lazy ``.to_dataframe()`` preserving Tara nulls
- Bioinformatic I/O inputs (DESeq2 CSV, TSV, ``.gz``, Parquet, optional ``.h5ad``) + ``IdBridge``
- 3-tier licensing (``academic_nc``, local LINCS ``local_import_only``) & zero silent fallback
- Ajuste #3: zero live ``LoadedPack``/mmap refs on ``_query_context`` (Windows ``shutil.rmtree``),
  Stage-1-only ``simulate_async`` Tara preservation, and sync-in-event-loop ``RuntimeError`` guards
- Ajuste #4: ``export_report`` rejects payloads lacking real ``ProvenanceBlockV2``
"""

from __future__ import annotations

import gzip
import importlib
import importlib.util
import json
import math
import shutil
import socket
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import respx

import phenocel as pc
import phenocel.sdk as sdk_mod
from phenocel.enrichment import (
    ENRICHR_ADD_LIST_URL,
    ENRICHR_ENRICH_URL,
    EUROPE_PMC_SEARCH_URL,
    THIRD_PARTY_PRIVACY_NOTICE,
    EnrichmentCache,
    EnrichmentClient,
)
from phenocel.functional import load_bundled_collection
from phenocel.io import LoadedDETable, NonFiniteAudit
from phenocel.packs import (
    CellLineStatsLayer,
    LoadedPack,
    PackLicenseError,
    PackNotAvailableError,
    PackPerturbationInput,
    ViabilityRowInput,
)
from phenocel.predictors import PredictionArtifact, PredictionRequest
from phenocel.schemas import (
    MRNA_VS_ENZYMATIC_NOTICE,
    RESEARCH_USE_ONLY_NOTICE_V2,
    ExportReportResponseV2,
    IdMappingReport,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponseV2,
    ViabilityAssessment,
)
from phenocel.scoring import SZALAI_PROLIF_DOWN, SZALAI_STRESS_UP, CoverageError
from phenocel.sdk import PackListResult, PhenoCel, ScreeningResultV2

HAS_H5PY = importlib.util.find_spec("h5py") is not None


def _make_synthetic_pack_inputs() -> dict[str, Any]:
    """Create deterministic synthetic DE table, metadata, basal, viability, and cell-line stats."""
    rng = np.random.default_rng(202606)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchor_genes = [
        "MTOR",
        "EGFR",
        "CD274",
        "TP53",
        "KMT2A",
        "H3-3A",
        "ABL1",
        "GPNMB",
        "MYC",
        "BCL2",
        "STAT3",
        "PIK3CA",
        *SZALAI_STRESS_UP,
        *SZALAI_PROLIF_DOWN,
    ]
    genes: list[str] = []
    seen: set[str] = set()
    for g in [*anchor_genes, *pw_genes]:
        if g not in seen:
            seen.add(g)
            genes.append(g)
        if len(genes) >= 160:
            break

    n_genes = len(genes)
    n_rows = 24
    de = rng.normal(0.0, 0.45, size=(n_rows, n_genes)).astype(np.float32)

    # Disease signature indices: 20 up genes (idx 20..39) and 20 down genes (idx 40..59)
    sig_up_idx = list(range(20, 40))
    sig_down_idx = list(range(40, 60))
    sig_up_genes = [genes[i] for i in sig_up_idx]
    sig_down_genes = [genes[i] for i in sig_down_idx]

    # Row 0: strong reverser + strong MTOR down modulator with experimental viability
    de[0, sig_up_idx] = -3.8 + rng.normal(0.0, 0.12, size=len(sig_up_idx))
    de[0, sig_down_idx] = 3.8 + rng.normal(0.0, 0.12, size=len(sig_down_idx))
    de[0, genes.index("MTOR")] = -2.4
    de[0, genes.index("CD274")] = -2.6
    de[0, genes.index("EGFR")] = 2.1

    # Row 1: analog reverser with UNMEASURED viability & UNMEASURED consensus (Tara null check)
    de[1, sig_up_idx] = -3.2 + rng.normal(0.0, 0.15, size=len(sig_up_idx))
    de[1, sig_down_idx] = 3.2 + rng.normal(0.0, 0.15, size=len(sig_down_idx))
    de[1, genes.index("MTOR")] = -1.6
    de[1, genes.index("CD274")] = -2.0
    de[1, genes.index("EGFR")] = 1.7

    # Row 2: pan-cytotoxic reverser (high Szalai stress + low viability_score)
    de[2, sig_up_idx] = -4.1
    de[2, sig_down_idx] = 4.1
    for g in SZALAI_STRESS_UP:
        de[2, genes.index(g)] = 5.4
    for g in SZALAI_PROLIF_DOWN:
        de[2, genes.index(g)] = -4.8

    # Row 3: CRISPR MTOR knockdown mimicking row 0 for Mode A gene="MTOR"
    de[3, sig_up_idx] = -3.5 + rng.normal(0.0, 0.12, size=len(sig_up_idx))
    de[3, sig_down_idx] = 3.5 + rng.normal(0.0, 0.12, size=len(sig_down_idx))
    de[3, genes.index("MTOR")] = -3.0

    # Inject partial Tara NaN on row 5
    de[5, 10:18] = np.nan
    measured_mask = np.isfinite(de)

    # Basal expression: MTOR measured (>0), EGFR measured (exact 0.0), TP53 not_measured (NaN)
    basal_mean = np.full(n_genes, 2.2, dtype=np.float32)
    basal_frac = np.full(n_genes, 0.65, dtype=np.float32)
    basal_mask = np.ones(n_genes, dtype=np.bool_)
    basal_mean[genes.index("MTOR")] = 2.5
    basal_frac[genes.index("MTOR")] = 0.75
    basal_mean[genes.index("EGFR")] = 0.0
    basal_frac[genes.index("EGFR")] = 0.0
    basal_mean[genes.index("TP53")] = np.nan
    basal_frac[genes.index("TP53")] = np.nan
    basal_mask[genes.index("TP53")] = False

    # Perturbation inputs
    pert_ids: list[str] = []
    perts: list[PackPerturbationInput] = []
    for i in range(n_rows):
        if i == 0:
            pid = "CMPD_RAPA_1"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="SirolimusAnalog1",
                    modality="small_molecule",
                    dose_um=1.0,
                    cell_line_scope="pan_line",
                    smiles_canonical="CC(=O)OC1=CC=CC=C1C(=O)O",
                    inchikey="BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
                    murcko_scaffold="c1ccccc1",
                    scaffold_cluster_id="SC_RAPA",
                    moa="mTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                    metadata_source="synthetic_v2",
                )
            )
        elif i == 1:
            pid = "CMPD_RAPA_2"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="SirolimusAnalog2",
                    modality="small_molecule",
                    dose_um=1.0,
                    cell_line_scope="pan_line",
                    murcko_scaffold="c1ccccc1",
                    scaffold_cluster_id="SC_RAPA",
                    moa="mTOR inhibitor",
                    clinical_phase="Phase 2",
                    known_targets=("MTOR",),
                    metadata_source="synthetic_v2",
                )
            )
        elif i == 2:
            pid = "CMPD_TOX_1"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="PanToxicAgent",
                    modality="small_molecule",
                    dose_um=10.0,
                    cell_line_scope="pan_line",
                    moa="Cytotoxic poison",
                    clinical_phase="Preclinical",
                    known_targets=(),
                    metadata_source="synthetic_v2",
                )
            )
        elif i == 3:
            pid = "CRISPR_MTOR"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="MTOR",
                    modality="crispr_knockdown",
                    dose_um=None,
                    cell_line_scope="pan_line",
                    moa="Genetic knockdown",
                    clinical_phase=None,
                    known_targets=("MTOR",),
                    metadata_source="synthetic_v2",
                )
            )
        else:
            pid = f"CMPD_BG_{i:02d}"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name=f"BackgroundCompound_{i:02d}",
                    modality="small_molecule",
                    dose_um=1.0 if i % 2 == 0 else 5.0,
                    cell_line_scope="pan_line",
                    moa="Background",
                    clinical_phase="Preclinical",
                    known_targets=(),
                    metadata_source="synthetic_v2",
                )
            )
        pert_ids.append(pid)

    # Experimental viability ONLY for row 0 (safe) and row 2 (pan-cytotoxic); others not_measured!
    viability_rows: list[ViabilityRowInput] = [
        ViabilityRowInput(viability_status="not_measured") for _ in range(n_rows)
    ]
    viability_rows[0] = ViabilityRowInput(
        viability_status="measured",
        experimental_source="emeraldbay_5d",
        viability_score=0.92,
        selectivity_index=0.10,
    )
    viability_rows[2] = ViabilityRowInput(
        viability_status="measured",
        experimental_source="emeraldbay_5d",
        viability_score=0.12,
        selectivity_index=0.05,
    )

    # Cell line stats over 3 lines; row 1 has 0 measured lines -> consensus=None (Tara null!)
    cell_lines = ("LUNG_A549", "BREAST_MCF7", "LIVER_HEPG2")
    g_sub = 100
    line_gene_indices = np.arange(g_sub, dtype=np.int32)
    pert_line_measured = np.ones((n_rows, len(cell_lines)), dtype=np.bool_)
    pert_line_measured[1, :] = False  # row 1 unmeasured across lines -> None consensus in Arrow!
    pair_p: list[int] = []
    pair_l: list[int] = []
    pair_de_list: list[np.ndarray] = []
    for r in range(n_rows):
        for li in range(len(cell_lines)):
            if bool(pert_line_measured[r, li]):
                pair_p.append(r)
                pair_l.append(li)
                noise = rng.normal(0.0, 0.08, size=g_sub).astype(np.float32)
                pair_de_list.append((de[r, :g_sub] + noise).astype(np.float16))

    cl_stats = CellLineStatsLayer(
        cell_lines=cell_lines,
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=np.asarray(pair_p, dtype=np.int32),
        pair_line_idx=np.asarray(pair_l, dtype=np.int32),
        pair_de=np.stack(pair_de_list, axis=0),
        line_gene_indices=line_gene_indices,
    )

    de_table = LoadedDETable(
        source_format="generic",
        perturbation_column="perturbation_id",
        perturbations=tuple(pert_ids),
        genes=tuple(genes),
        lfc_matrix=de,
        stat_matrix=None,
        padj_matrix=None,
        measured_mask=measured_mask,
        id_mapping_report=IdMappingReport(n_input=n_genes, n_resolved_exact=n_genes),
        nonfinite_audit=NonFiniteAudit(
            n_total_entries=n_rows * n_genes,
            n_nan=int(np.sum(~measured_mask)),
            n_pos_inf=0,
            n_neg_inf=0,
            n_reclassified_to_not_measured=int(np.sum(~measured_mask)),
            affected_genes={},
        ),
        warnings=(),
    )

    return {
        "de_table": de_table,
        "genes": genes,
        "sig_up_genes": sig_up_genes,
        "sig_down_genes": sig_down_genes,
        "perturbations": perts,
        "basal_mean": basal_mean,
        "basal_frac": basal_frac,
        "basal_mask": basal_mask,
        "viability_rows": viability_rows,
        "cell_line_stats": cl_stats,
        "cell_lines": cell_lines,
        "doses_um": (1.0, 5.0, 10.0),
    }


def _build_pack_on_disk(
    pack_root: Path,
    *,
    pack_id: str = "synth_v2_pack",
    version: str = "0.1.0",
    license_tier: str = "commercial_safe",
    compute_hooks: bool = True,
) -> tuple[Path, dict[str, Any]]:
    data = _make_synthetic_pack_inputs()
    res = pc.build_pack(
        data["de_table"],
        pack_id=pack_id,
        version=version,
        pack_root=pack_root,
        license_tier=license_tier,
        upstream_license="CC0-1.0" if license_tier == "commercial_safe" else "CC-BY-NC-4.0",
        attribution="Synthetic V2-S6 Unit Test Fixture",
        perturbations=data["perturbations"],
        cell_lines=data["cell_lines"],
        doses_um=data["doses_um"],
        basal_mean=data["basal_mean"],
        basal_expressed_frac=data["basal_frac"],
        basal_measured_mask=data["basal_mask"],
        cell_line_stats=data["cell_line_stats"],
        viability_rows=data["viability_rows"],
        compute_hooks=compute_hooks,
        overwrite=True,
    )
    return res.pack_dir, data


def _write_deseq2_signature_csv(
    path: Path,
    up_genes: list[str],
    down_genes: list[str],
    *,
    include_aliases_and_tara: bool = True,
) -> None:
    lines = ['"","baseMean","log2FoldChange","lfcSE","stat","pvalue","padj"']
    if include_aliases_and_tara:
        # PDL1 -> CD274, ENSG00000146648.19 -> EGFR, MLL -> KMT2A (NA -> not_measured),
        # H3F3A -> H3-3A (Inf -> not_measured), ABL1 exact 0.0 (measured), UNRESOLVED_XYZ
        lines.append('"PDL1",250.0,3.20,0.2,12.0,1e-12,1e-10')
        lines.append('"ENSG00000146648.19",420.0,-2.90,0.2,-11.5,1e-11,1e-9')
        lines.append('"MLL",30.0,NA,0.4,NA,NA,NA')
        lines.append('"H3F3A",45.0,Inf,0.3,Inf,0.0,0.0')
        lines.append('"ABL1",120.0,0.0,0.1,0.0,0.99,0.99')
        lines.append('"UNRESOLVED_FAKE_XYZ",80.0,2.5,0.2,6.0,1e-4,1e-3')
    for idx, g in enumerate(up_genes):
        lines.append(f'"{g}",300.0,{3.5 - idx * 0.02:.4f},0.2,{10.0 - idx * 0.1:.3f},1e-8,1e-6')
    for idx, g in enumerate(down_genes):
        lines.append(f'"{g}",280.0,{-3.5 + idx * 0.02:.4f},0.2,{-10.0 + idx * 0.1:.3f},1e-8,1e-6')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _lock_all_network(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Monkeypatch ``socket.socket`` and ``httpx`` clients to forbid all outbound network I/O."""
    counters = {"sockets": 0, "httpx_sync": 0, "httpx_async": 0}

    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        counters["sockets"] += 1
        raise AssertionError("Outbound socket forbidden in default air-gapped mode")

    def _forbid_sync_send(self: Any, *args: Any, **kwargs: Any) -> Any:
        counters["httpx_sync"] += 1
        raise AssertionError("Outbound httpx.Client.send forbidden in default air-gapped mode")

    async def _forbid_async_send(self: Any, *args: Any, **kwargs: Any) -> Any:
        counters["httpx_async"] += 1
        raise AssertionError("Outbound httpx.AsyncClient.send forbidden in default air-gapped mode")

    monkeypatch.setattr(socket.socket, "__init__", _forbid_socket)
    monkeypatch.setattr(httpx.Client, "send", _forbid_sync_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", _forbid_async_send)
    return counters


# ----------------------------------------------------------------------
# 1. Hard Air-Gapped 0-Socket End-to-End Test (Ajuste #4 — BLOCKING)
# ----------------------------------------------------------------------


def test_hard_air_gapped_zero_socket_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every core SDK operation executes end-to-end with 0 sockets and 0 HTTP calls."""
    pack_root = tmp_path / "packs"
    counters = _lock_all_network(monkeypatch)

    # 0. Build full Pack v2 with compute_hooks=True under active network lock
    pack_dir, data = _build_pack_on_disk(pack_root, pack_id="airgap_pack", compute_hooks=True)
    sig_up = data["sig_up_genes"]
    sig_down = data["sig_down_genes"]

    # 1. list_packs(include_remote=False)
    listed = pc.list_packs(pack_root=pack_root, include_remote=False, offline=True)
    assert isinstance(listed, PackListResult)
    assert [p.pack_id for p in listed.packs] == ["airgap_pack"]
    assert listed.packs[0].installed_locally is True

    # 2. inspect_pack(...) — verify szalai, pathway_activity, null_distributions & basal_expr
    info = pc.inspect_pack("airgap_pack", pack_root=pack_root, verify_sha256=True, offline=True)
    assert info["pack_id"] == "airgap_pack"
    assert info["sha256_verified"] is True
    assert "pathway_activity" in info["layers_available"]
    assert (pack_dir / "null_distributions.npz").is_file()
    assert (pack_dir / "basal_expr.npz").is_file()
    with PhenoCel(pack_root=pack_root, offline=True) as _chk:
        _loaded = _chk._load_pack("airgap_pack")
        assert np.any(np.isfinite(_loaded.metadata.szalai_acute_stress_z))
        assert np.any(np.isfinite(_loaded.metadata.szalai_prolif_arrest_z))

    # 3. build_pack(...) from multi-perturbation scanpy CSV DE table under strict network lock
    de_csv = tmp_path / "mini_de.csv"
    de_csv.write_text(
        "group,names,scores,logfoldchanges,pvals,pvals_adj\n"
        "DRUG_A,MTOR,-8.2,-2.1,1e-7,1e-6\n"
        "DRUG_A,EGFR,6.5,1.8,1e-6,1e-5\n"
        "DRUG_A,TP53,1.2,0.4,1e-2,2e-2\n"
        "DRUG_B,MTOR,4.3,1.2,1e-4,1e-3\n"
        "DRUG_B,EGFR,-5.1,-1.5,1e-5,1e-4\n"
        "DRUG_B,TP53,-2.0,-0.6,1e-2,3e-2\n",
        encoding="utf-8",
        newline="\n",
    )
    csv_build = pc.build_pack(
        de_csv,
        pack_id="csv_built_pack",
        pack_root=pack_root,
        compute_hooks=True,
        overwrite=True,
    )
    assert csv_build.manifest.pack_id == "csv_built_pack"
    assert csv_build.manifest.n_perturbations == 2
    assert csv_build.manifest.n_genes == 3

    # 4. Mode A: search(...) by perturbation_id and by CRISPR gene
    res_a_pid = pc.search(
        pack="airgap_pack",
        perturbation_id="CMPD_RAPA_1",
        pack_root=pack_root,
        offline=True,
        top_k=5,
    )
    assert isinstance(res_a_pid, ScreeningResultV2)
    assert res_a_pid.mode == "mode_a_phenocopy"
    assert res_a_pid.provenance.air_gapped is True
    assert len(res_a_pid.results) >= 1

    res_a_gene = pc.search(
        pack="airgap_pack",
        gene="MTOR",
        pack_root=pack_root,
        offline=True,
        top_k=5,
    )
    assert res_a_gene.mode == "mode_a_phenocopy"
    assert any(r.perturbation_id == "CMPD_RAPA_1" for r in res_a_gene.results)

    # 5. Mode B: reverse(...) from DESeq2 CSV, TSV, .gz, Parquet, discrete lists, and lfc_map
    deseq_csv = tmp_path / "disease_deseq2.csv"
    _write_deseq2_signature_csv(deseq_csv, sig_up, sig_down, include_aliases_and_tara=True)

    tsv_path = tmp_path / "disease.tsv"
    tsv_lines = ["gene\tlogFC\tP.Value\tadj.P.Val"]
    tsv_lines += [f"{g}\t3.0\t1e-6\t1e-5" for g in sig_up]
    tsv_lines += [f"{g}\t-3.0\t1e-6\t1e-5" for g in sig_down]
    tsv_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8", newline="\n")

    gz_path = tmp_path / "disease.tsv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(tsv_lines) + "\n")

    pq_path = tmp_path / "disease.parquet"
    pq.write_table(
        pa.table(
            {
                "gene_symbol": [*sig_up, *sig_down],
                "lfc": [3.0] * len(sig_up) + [-3.0] * len(sig_down),
            }
        ),
        pq_path,
    )

    lfc_map = {**{g: 3.0 for g in sig_up}, **{g: -3.0 for g in sig_down}}

    res_b_csv = pc.reverse(deseq_csv, pack="airgap_pack", pack_root=pack_root, offline=True)
    res_b_tsv = pc.reverse(tsv_path, pack="airgap_pack", pack_root=pack_root, offline=True)
    res_b_gz = pc.reverse(gz_path, pack="airgap_pack", pack_root=pack_root, offline=True)
    res_b_pq = pc.reverse(pq_path, pack="airgap_pack", pack_root=pack_root, offline=True)
    res_b_disc = pc.reverse(
        pack="airgap_pack",
        up_genes=sig_up,
        down_genes=sig_down,
        pack_root=pack_root,
        offline=True,
    )
    res_b_lfc = pc.reverse(
        pack="airgap_pack",
        lfc_map=lfc_map,
        pack_root=pack_root,
        offline=True,
    )

    for res_b in (res_b_csv, res_b_tsv, res_b_gz, res_b_pq, res_b_disc, res_b_lfc):
        assert res_b.mode == "mode_b_reversal"
        assert res_b.provenance.air_gapped is True
        assert len(res_b.results) >= 1
        assert res_b.results[0].perturbation_id in {"CMPD_RAPA_1", "CMPD_RAPA_2", "CMPD_TOX_1"}

    # 6. Mode C: target(...) verifying Tara basal_status measured vs not_measured + notice
    res_c = pc.target(
        ["MTOR", "EGFR", "TP53"],
        pack="airgap_pack",
        direction="down",
        pack_root=pack_root,
        offline=True,
        allow_low_signal=True,
    )
    assert res_c.mode == "mode_c_target_modulation"
    assert res_c.provenance.air_gapped is True
    basal_by_gene = {b.gene: b for b in res_c.target_basal_summaries}
    assert all(
        b.mrna_vs_enzymatic_notice == MRNA_VS_ENZYMATIC_NOTICE
        for b in res_c.target_basal_summaries
    )
    assert basal_by_gene["MTOR"].basal_status == "measured"
    assert basal_by_gene["MTOR"].basal_mean_expr == pytest.approx(2.5, abs=0.05)
    assert basal_by_gene["EGFR"].basal_status == "measured"
    assert basal_by_gene["EGFR"].basal_mean_expr == 0.0
    assert basal_by_gene["TP53"].basal_status == "not_measured"
    assert basal_by_gene["TP53"].basal_mean_expr is None

    # 7. explain(res, candidate_id=...) default offline -> air_gapped=True, privacy_notice=None
    top_cand_id = res_b_csv.results[0].perturbation_id
    expl = pc.explain(res_b_csv, candidate_id=top_cand_id, pack_root=pack_root, offline=True)
    assert expl.candidate.perturbation_id == top_cand_id
    assert expl.provenance.air_gapped is True
    assert expl.third_party_privacy_notice is None
    assert expl.enrichment_external is None
    assert expl.literature_external is None

    # 8. export_report(res, path) -> ExportReportResponseV2 + UTF-8 LF HTML with RUO & title
    report_path = tmp_path / "report.html"
    report_title = "Air-Gapped V2-S6 Report"
    export_resp = pc.export_report(res_b_csv, report_path, title=report_title)
    assert isinstance(export_resp, ExportReportResponseV2)
    assert Path(export_resp.output_path).is_file()
    raw_bytes = Path(export_resp.output_path).read_bytes()
    assert b"\r" not in raw_bytes, "HTML report must use pure LF line endings"
    html_text = raw_bytes.decode("utf-8")
    assert report_title in html_text
    assert RESEARCH_USE_ONLY_NOTICE_V2 in html_text or "Research Use Only" in html_text

    # Hard 0-socket & 0-HTTP assertion
    assert counters == {"sockets": 0, "httpx_sync": 0, "httpx_async": 0}


# ----------------------------------------------------------------------
# 2. Opt-in External Enrichment & Privacy Notice
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_opt_in_external_enrichment_offline_and_mocked_privacy_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in external enrichment degrades cleanly offline and emits privacy notice when enabled."""
    pack_root = tmp_path / "packs"
    _, data = _build_pack_on_disk(pack_root, pack_id="enr_pack", compute_hooks=True)
    sig_up = data["sig_up_genes"]
    sig_down = data["sig_down_genes"]

    # Case A: offline=True with strict socket lock -> status="offline", 0 sockets, privacy notice
    counters = _lock_all_network(monkeypatch)
    with PhenoCel(pack_root=pack_root, offline=True) as client:
        res = client.reverse(pack="enr_pack", up_genes=sig_up, down_genes=sig_down)
        cand_id = res.results[0].perturbation_id
        expl_off = await client.explain_async(
            res,
            candidate_id=cand_id,
            enrichment_provider="enrichr",
            include_literature=True,
        )
    assert counters == {"sockets": 0, "httpx_sync": 0, "httpx_async": 0}
    assert expl_off.enrichment_external is not None
    assert expl_off.enrichment_external["status"] == "offline"
    assert expl_off.literature_external is not None
    assert expl_off.literature_external["status"] == "offline"
    assert expl_off.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
    assert expl_off.provenance.air_gapped is True

    # Restore network monkeypatches so respx can intercept httpx cleanly
    monkeypatch.undo()

    # Case B: mocked respx + injected online EnrichmentClient -> status="ok", air_gapped=False
    enrichr_payload = {
        "MSigDB_Hallmark_2020": [
            [1, "mTORC1 Signaling", 1.0e-6, 12.5, 110.0, sig_up[:3], 2.0e-5, 1.0e-6, 2.0e-5]
        ]
    }
    epmc_payload = {
        "version": "6.9",
        "hitCount": 1,
        "resultList": {
            "result": [
                {
                    "id": "38000001",
                    "source": "MED",
                    "pmid": "38000001",
                    "title": "mTOR pathway modulation in synthetic assay",
                    "pubYear": "2025",
                }
            ]
        },
    }
    cache = EnrichmentCache(tmp_path / "enr_cache.sqlite")
    with respx.mock(assert_all_called=True) as router:
        router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(
                200,
                text=json.dumps({"shortId": "abc99", "userListId": 998877}),
                headers={"content-type": "text/html; charset=utf-8"},
            )
        )
        router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(200, json=enrichr_payload)
        )
        router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(200, json=epmc_payload)
        )
        async with EnrichmentClient(cache=cache, min_interval_s=0.0, offline=False) as enr_client:
            with PhenoCel(
                pack_root=pack_root,
                offline=True,
                enrichment_client=enr_client,
            ) as client:
                expl_on = await client.explain_async(
                    res,
                    candidate_id=cand_id,
                    enrichment_provider="enrichr",
                    include_literature=True,
                )

    assert expl_on.enrichment_external is not None
    assert expl_on.enrichment_external["status"] == "ok"
    assert expl_on.literature_external is not None
    assert expl_on.literature_external["status"] == "ok"
    assert expl_on.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
    assert expl_on.provenance.air_gapped is False


# ----------------------------------------------------------------------
# 3. Ergonomic .to_arrow() & Strictly Lazy .to_dataframe()
# ----------------------------------------------------------------------


def test_to_arrow_and_strictly_lazy_to_dataframe_preserves_tara_nulls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``.to_arrow()`` preserves Tara nulls; ``.to_dataframe()`` stays strictly lazy."""
    assert "pandas" not in sys.modules

    pack_root = tmp_path / "packs"
    _, data = _build_pack_on_disk(pack_root, pack_id="arrow_pack", compute_hooks=True)

    with PhenoCel(pack_root=pack_root, offline=True) as client:
        res = client.reverse(
            pack="arrow_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            top_k=10,
            use_multiline_consensus=True,
        )
        res_no_cons = client.reverse(
            pack="arrow_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            top_k=10,
            use_multiline_consensus=False,
        )
        listed = client.list_packs(include_remote=False)

    # ScreeningResultV2.to_arrow() with multi-line consensus
    tbl = res.to_arrow()
    assert isinstance(tbl, pa.Table)
    assert tbl.num_rows == len(res.results)

    pids = tbl.column("perturbation_id").to_pylist()
    assert "CMPD_RAPA_1" in pids
    idx_measured = pids.index("CMPD_RAPA_1")
    # Pick any returned candidate without experimental viability (Tara null check)
    idx_unmeasured_viab = next(
        i
        for i, st in enumerate(tbl.column("viability_status").to_pylist())
        if st == "not_measured"
    )

    assert tbl.column("viability_status")[idx_measured].as_py() == "measured"
    assert tbl.column("viability_score")[idx_measured].as_py() == pytest.approx(0.92, abs=1e-4)
    assert tbl.column("n_lines_measured")[idx_measured].as_py() == 3

    assert tbl.column("viability_status")[idx_unmeasured_viab].as_py() == "not_measured"
    assert tbl.column("viability_score")[idx_unmeasured_viab].is_valid is False
    assert tbl.column("viability_score")[idx_unmeasured_viab].as_py() is None

    # With use_multiline_consensus=False, consensus fields are strictly Arrow nulls (never 0.0!)
    tbl_no_cons = res_no_cons.to_arrow()
    assert "CMPD_RAPA_2" in tbl_no_cons.column("perturbation_id").to_pylist()
    idx_rapa2 = tbl_no_cons.column("perturbation_id").to_pylist().index("CMPD_RAPA_2")
    assert tbl_no_cons.column("viability_score")[idx_rapa2].is_valid is False
    assert tbl_no_cons.column("n_lines_measured")[idx_rapa2].is_valid is False
    assert tbl_no_cons.column("support_fraction")[idx_rapa2].is_valid is False
    assert tbl_no_cons.column("support_fraction")[idx_rapa2].as_py() is None

    # backend="pyarrow" returns pa.Table
    tbl_via_df = res.to_dataframe(backend="pyarrow")
    assert isinstance(tbl_via_df, pa.Table)
    assert tbl_via_df.num_rows == tbl.num_rows

    # PackListResult.to_arrow() and .to_dataframe(backend="pyarrow")
    pack_tbl = listed.to_arrow()
    assert isinstance(pack_tbl, pa.Table)
    assert pack_tbl.column("pack_id").to_pylist() == ["arrow_pack"]
    assert isinstance(listed.to_dataframe(backend="pyarrow"), pa.Table)

    # Invalid backend raises ValueError
    with pytest.raises(ValueError, match="Unsupported backend"):
        res.to_dataframe(backend="polars")  # type: ignore[arg-type]

    # When pandas is absent -> clear ImportError mentioning .to_arrow()
    orig_import_module = importlib.import_module

    def _block_pandas(name: str, package: str | None = None) -> Any:
        if name == "pandas":
            raise ImportError("No module named 'pandas'")
        return orig_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", _block_pandas)
    with pytest.raises(ImportError, match=r"\.to_arrow\(\)"):
        res.to_dataframe()
    with pytest.raises(ImportError, match=r"\.to_arrow\(\)"):
        listed.to_dataframe()

    # When pandas is mocked/present -> delegates to table.to_pandas() cleanly
    fake_pandas = types.ModuleType("pandas")
    monkeypatch.setitem(sys.modules, "pandas", fake_pandas)
    monkeypatch.setattr(importlib, "import_module", orig_import_module)

    class _FakeArrowTable:
        def __init__(self, n_rows: int) -> None:
            self.num_rows = n_rows

        def to_pandas(self) -> dict[str, int]:
            return {"mock_df_rows": self.num_rows}

    monkeypatch.setattr(
        sdk_mod,
        "screening_to_arrow",
        lambda r: _FakeArrowTable(len(r.results)),
    )
    monkeypatch.setattr(
        PackListResult,
        "to_arrow",
        lambda self: _FakeArrowTable(len(self.packs)),
    )
    assert res.to_dataframe() == {"mock_df_rows": len(res.results)}
    assert listed.to_dataframe() == {"mock_df_rows": 1}


# ----------------------------------------------------------------------
# 4. Bioinformatic I/O Inputs + IdBridge + Optional .h5ad
# ----------------------------------------------------------------------


def test_bioinformatics_io_inputs_and_id_bridge_tara(tmp_path: Path) -> None:
    """``reverse()`` resolves aliases/Ensembl IDs, reports IdMappingReport, and keeps Tara NaNs."""
    pack_root = tmp_path / "packs"
    _, data = _build_pack_on_disk(pack_root, pack_id="io_pack", compute_hooks=True)

    deseq_csv = tmp_path / "deseq2_aliases.csv"
    _write_deseq2_signature_csv(
        deseq_csv,
        data["sig_up_genes"],
        data["sig_down_genes"],
        include_aliases_and_tara=True,
    )

    res = pc.reverse(deseq_csv, pack="io_pack", pack_root=pack_root, offline=True)
    assert res.id_mapping_report is not None
    assert (
        res.id_mapping_report.n_resolved_alias + res.id_mapping_report.n_resolved_prev_symbol
    ) >= 1  # PDL1 -> CD274, MLL -> KMT2A, H3F3A -> H3-3A
    assert res.id_mapping_report.n_resolved_ensembl >= 1  # ENSG00000146648.19 -> EGFR
    assert res.id_mapping_report.n_unresolved >= 1  # UNRESOLVED_FAKE_XYZ
    # NA/Inf rows (KMT2A, H3-3A) were dropped from quantitative LFC map, NOT imputed to 0.0
    assert res.n_genes_measured >= len(data["sig_up_genes"]) + len(data["sig_down_genes"])


@pytest.mark.skipif(not HAS_H5PY, reason="Requires optional [io] dependency h5py>=3.10")
def test_h5ad_build_pack_and_reverse_tara(tmp_path: Path) -> None:
    """Build Pack v2 from ``.h5ad`` via ``pc.build_pack`` and screen preserving Tara NaN!=0.0."""
    import h5py

    h5_path = tmp_path / "synthetic.h5ad"
    rng = np.random.default_rng(77)
    genes = [
        b"PDL1",  # alias -> CD274
        b"ENSG00000146648.19",  # Ensembl -> EGFR
        b"MTOR",
        b"TP53",
        b"MYC",
        b"BCL2",
        b"STAT3",
        b"PIK3CA",
        b"ABL1",
        b"KRAS",
        b"BRAF",
        b"CDK4",
    ]
    n_obs = 10
    mat = rng.normal(0.0, 0.5, size=(n_obs, len(genes))).astype(np.float32)
    mat[0, :6] = -3.0
    mat[0, 6:] = 3.0
    mat[1, 0] = np.nan  # Tara not_measured
    mat[1, 1] = 0.0  # Measured 0.0

    with h5py.File(h5_path, "w") as fh:
        fh.create_dataset("X", data=mat)
        obs = fh.create_group("obs")
        obs.attrs["_index"] = b"obs_id"
        obs.create_dataset(
            "obs_id",
            data=np.asarray([f"H5_PERT_{i}".encode() for i in range(n_obs)]),
        )
        var = fh.create_group("var")
        var.attrs["_index"] = b"gene_id"
        var.create_dataset("gene_id", data=np.asarray(genes))

    pack_root = tmp_path / "h5_packs"
    built = pc.build_pack(h5_path, pack_id="h5_pack", pack_root=pack_root, compute_hooks=True)
    assert built.manifest.n_perturbations == n_obs
    assert built.manifest.n_genes == len(genes)

    with PhenoCel(pack_root=pack_root, offline=True) as client:
        loaded = client._load_pack("h5_pack")
        vals, mask = loaded.gene_de_row(1)
        cd274_col = loaded.gene_metadata.gene_to_col["CD274"]
        egfr_col = loaded.gene_metadata.gene_to_col["EGFR"]
        assert bool(mask[cd274_col]) is False
        assert math.isnan(float(vals[cd274_col]))
        assert bool(mask[egfr_col]) is True
        assert float(vals[egfr_col]) == 0.0

        res = client.reverse(
            pack="h5_pack",
            up_genes=["CD274", "EGFR", "MTOR", "TP53", "MYC", "BCL2"],
            down_genes=["STAT3", "PIK3CA", "ABL1", "KRAS", "BRAF", "CDK4"],
            allow_low_signal=True,
        )
        assert res.results[0].perturbation_id == "H5_PERT_0"


# ----------------------------------------------------------------------
# 5. 3-Tier Licensing & Zero Silent Substitution
# ----------------------------------------------------------------------


def test_three_tier_licensing_and_zero_silent_substitution(tmp_path: Path) -> None:
    """Enforces ``academic_nc`` gating, local LINCS tier, and zero silent substitution."""
    pack_root = tmp_path / "packs"
    _build_pack_on_disk(
        pack_root,
        pack_id="comm_pack",
        license_tier="commercial_safe",
        compute_hooks=True,
    )
    _, data = _build_pack_on_disk(
        pack_root,
        pack_id="nc_pack",
        license_tier="academic_nc",
        compute_hooks=True,
    )

    # Default commercial_safe listing hides academic_nc
    default_list = pc.list_packs(pack_root=pack_root, include_remote=False, offline=True)
    assert [p.pack_id for p in default_list.packs] == ["comm_pack"]

    # Accessing academic_nc without allow_non_commercial=True raises PackLicenseError
    with pytest.raises(PackLicenseError):
        pc.inspect_pack("nc_pack", pack_root=pack_root, offline=True)
    with pytest.raises(PackLicenseError):
        pc.reverse(
            pack="nc_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            pack_root=pack_root,
            offline=True,
        )

    # Opt-in allow_non_commercial=True grants access
    nc_list = pc.list_packs(
        pack_root=pack_root,
        allow_non_commercial=True,
        include_remote=False,
        offline=True,
    )
    assert {p.pack_id for p in nc_list.packs} == {"comm_pack", "nc_pack"}
    nc_res = pc.reverse(
        pack="nc_pack",
        up_genes=data["sig_up_genes"],
        down_genes=data["sig_down_genes"],
        pack_root=pack_root,
        allow_non_commercial=True,
        offline=True,
    )
    assert nc_res.provenance.license_tier == "academic_nc"

    # Zero silent substitution: missing pack, missing dose, missing cell line all raise explicitly
    with pytest.raises(PackNotAvailableError):
        pc.reverse(
            pack="nonexistent_pack_xyz",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            pack_root=pack_root,
            offline=True,
        )
    with pytest.raises(CoverageError):
        pc.reverse(
            pack="comm_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            dose_um=999.0,
            pack_root=pack_root,
            offline=True,
        )
    with pytest.raises(CoverageError):
        pc.reverse(
            pack="comm_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
            cell_lines=["NONEXISTENT_LINE_999"],
            pack_root=pack_root,
            offline=True,
        )

    # Local LINCS tabular import -> license_tier="local_import_only"
    lincs_in = tmp_path / "lincs_in"
    lincs_in.mkdir()
    (lincs_in / "gene_info.txt").write_text(
        "pr_gene_id\tpr_gene_symbol\tpr_is_lm\tpr_is_bing\n"
        "7157\tTP53\t1\t1\n"
        "1956\tEGFR\t1\t1\n"
        "2475\tMTOR\t0\t1\n",
        encoding="utf-8",
        newline="\n",
    )
    (lincs_in / "sig_info.txt").write_text(
        "sig_id\tpert_id\tpert_iname\tpert_type\tcell_id\tpert_idose\tpert_dose\tpert_dose_unit\tpert_itime\n"
        "SIG_1\tBRD-A001\terlotinib\ttrt_cp\tA549\t1 uM\t1\tuM\t24 h\n"
        "SIG_2\tBRD-A002\trapamycin\ttrt_cp\tMCF7\t10 uM\t10\tuM\t24 h\n",
        encoding="utf-8",
        newline="\n",
    )
    (lincs_in / "matrix.tsv").write_text(
        "gene_id\tSIG_1\tSIG_2\n"
        "7157\t1.5\t-2.0\n"
        "1956\t-3.0\tNA\n"
        "2475\t0.0\t2.5\n",
        encoding="utf-8",
        newline="\n",
    )
    lincs_res = pc.import_lincs(
        pack_root=pack_root,
        offline=True,
        matrix_path=lincs_in / "matrix.tsv",
        gene_info_path=lincs_in / "gene_info.txt",
        sig_info_path=lincs_in / "sig_info.txt",
        pack_id="lincs_local_sdk",
        overwrite=True,
    )
    assert lincs_res.manifest.license_tier == "local_import_only"
    assert lincs_res.manifest.evidence_tier == "experimental_direct"


@pytest.mark.skipif(not HAS_H5PY, reason="Requires optional [io] dependency h5py>=3.10")
def test_import_lincs_local_gctx_license_tier(tmp_path: Path) -> None:
    """Local LINCS GCTX import via ``pc.import_lincs`` produces ``local_import_only`` Pack v2."""
    import h5py

    lincs_in = tmp_path / "lincs_gctx"
    lincs_in.mkdir()
    (lincs_in / "gene_info.txt").write_text(
        "pr_gene_id\tpr_gene_symbol\tpr_is_lm\tpr_is_bing\n"
        "7157\tTP53\t1\t1\n"
        "1956\tEGFR\t1\t1\n"
        "2475\tMTOR\t0\t1\n",
        encoding="utf-8",
        newline="\n",
    )
    (lincs_in / "sig_info.txt").write_text(
        "sig_id\tpert_id\tpert_iname\tpert_type\tcell_id\tpert_idose\tpert_dose\tpert_dose_unit\tpert_itime\n"
        "SIG_1\tBRD-A001\terlotinib\ttrt_cp\tA549\t1 uM\t1\tuM\t24 h\n"
        "SIG_2\tBRD-A002\trapamycin\ttrt_cp\tMCF7\t10 uM\t10\tuM\t24 h\n",
        encoding="utf-8",
        newline="\n",
    )
    gctx_path = lincs_in / "level5.gctx"
    with h5py.File(gctx_path, "w") as hf:
        hf.create_dataset("/0/META/ROW/id", data=np.asarray(["7157", "1956", "2475"], dtype="S"))
        hf.create_dataset("/0/META/COL/id", data=np.asarray(["SIG_1", "SIG_2"], dtype="S"))
        hf.create_dataset(
            "/0/DATA/0/matrix",
            data=np.array([[1.5, -2.5, 0.0], [-1.0, np.nan, 2.0]], dtype=np.float32),
        )

    pack_root = tmp_path / "lincs_packs"
    lincs_res = pc.import_lincs(
        pack_root=pack_root,
        offline=True,
        matrix_path=gctx_path,
        gene_info_path=lincs_in / "gene_info.txt",
        sig_info_path=lincs_in / "sig_info.txt",
        pack_id="lincs_gctx_sdk",
        overwrite=True,
    )
    assert lincs_res.manifest.license_tier == "local_import_only"
    assert lincs_res.manifest.n_perturbations == 2
    assert lincs_res.manifest.n_genes == 3


# ----------------------------------------------------------------------
# 6. Ajuste #3 Checks (No mmap leak, Stage-1-only Tara, Event-Loop Guards)
# ----------------------------------------------------------------------


def test_ajuste_3_query_context_holds_no_live_pack_or_mmap_windows_rmtree(tmp_path: Path) -> None:
    """``_query_context`` holds zero live ``LoadedPack``/mmap refs so ``shutil.rmtree`` succeeds."""
    pack_root = tmp_path / "ephemeral_packs"
    _, data = _build_pack_on_disk(pack_root, pack_id="rmtree_pack", compute_hooks=True)

    with PhenoCel(pack_root=pack_root, offline=True) as client:
        res = client.reverse(
            pack="rmtree_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
        )

    ctx = res._query_context
    assert ctx is not None
    for field_name in vars(ctx):
        val = getattr(ctx, field_name)
        assert not isinstance(val, (LoadedPack, np.memmap)), (
            f"_query_context.{field_name} leaked live pack/mmap reference: {type(val)}"
        )

    # Windows-critical: deleting pack_root while `res` is alive must NOT raise WinError 32
    shutil.rmtree(pack_root)
    assert not pack_root.exists()
    # Result remains fully usable after pack deletion
    assert res.to_arrow().num_rows == len(res.results)


class _Stage1OnlyMockPredictor:
    """Mock Layer 3 predictor returning RPE1 Stage-1-only (``stage2_status='not_measured'``)."""

    predictor_id = "mock-cellgemma-rpe1"
    evidence_tier = "virtual_cell_gpu"
    license_tier = "commercial_safe"
    upstream_license = "Apache-2.0"

    def __init__(
        self,
        *,
        genes: tuple[str, ...],
        stage1_up: tuple[str, ...],
        stage1_down: tuple[str, ...],
    ) -> None:
        self._genes = genes
        self._stage1_up = stage1_up
        self._stage1_down = stage1_down

    async def predict(self, request: PredictionRequest) -> PredictionArtifact:
        return PredictionArtifact(
            predictor_id=self.predictor_id,
            spec=request.spec,
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status=request.domain_status,
            stage2_status="not_measured",
            genes=self._genes,
            predicted_lfc=None,
            measured_mask=np.zeros(len(self._genes), dtype=np.bool_),
            stage1_up=self._stage1_up,
            stage1_down=self._stage1_down,
            viability=ViabilityAssessment(
                viability_status="not_measured",
                severity="not_measured",
                indication_context=request.indication_context,
                advisory_note="Viability not measured for Stage-1-only virtual cell simulation.",
            ),
            confidence=QueryConfidence(
                status="moderate",
                reasons=["stage1_only_unmeasured_stage2"],
                advisory_note="RPE1 Stage-1-only prediction; Stage 2 continuous LFC not_measured.",
            ),
            provenance=ProvenanceBlockV2(
                pack_id=request.spec.pack_id,
                pack_version="0.1.0",
                evidence_tier="virtual_cell_gpu",
                license_tier="commercial_safe",
                upstream_license="Apache-2.0",
                cell_lines_scope=[request.spec.cell_line or "RPE1"],
                predictor_id=self.predictor_id,
                quantization="bf16",
                domain_status=request.domain_status,
                scoring_method="stage1_only",
                indication_context=request.indication_context,
                air_gapped=True,
            ),
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_ajuste_3_simulate_async_stage1_only_tara_and_event_loop_guards(
    tmp_path: Path,
) -> None:
    """``simulate_async`` honors Stage-1-only Tara semantics; sync wrappers guard active loops."""
    pack_root = tmp_path / "packs"
    _, data = _build_pack_on_disk(pack_root, pack_id="sim_pack", compute_hooks=True)
    spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="sim_pack",
        cell_line="RPE1",
        drug_name="NOVEL_CMPD_001",
        smiles="CCO",
        concentration_um=1.0,
    )

    # 1. Stage-1-only with discrete DEGs -> preserves virtual_cell_gpu without 0.0 imputation
    mock_pred = _Stage1OnlyMockPredictor(
        genes=tuple(data["genes"]),
        stage1_up=tuple(data["sig_up_genes"]),
        stage1_down=tuple(data["sig_down_genes"]),
    )
    with PhenoCel(pack_root=pack_root, offline=True) as client:
        summary = await client.simulate_async(
            spec,
            search_pack="sim_pack",
            search_direction="reverse",
            predictor=mock_pred,  # type: ignore[arg-type]
        )
        assert summary.provenance.evidence_tier == "virtual_cell_gpu"
        assert summary.artifact_handle.n_genes_measured == 0
        assert summary.search_summary is not None
        assert summary.search_summary.provenance.evidence_tier == "virtual_cell_gpu"
        assert summary.search_summary.provenance.predictor_id == "mock-cellgemma-rpe1"
        assert any("stage2_status='not_measured'" in w for w in summary.warnings)

        # 2. Stage-1-only with EMPTY DEGs -> abstains cleanly without 0.0 imputation
        empty_pred = _Stage1OnlyMockPredictor(
            genes=tuple(data["genes"]),
            stage1_up=(),
            stage1_down=(),
        )
        empty_summary = await client.simulate_async(
            spec,
            search_pack="sim_pack",
            predictor=empty_pred,  # type: ignore[arg-type]
        )
        assert empty_summary.search_summary is not None
        assert empty_summary.search_summary.confidence.status == "abstain"
        assert empty_summary.search_summary.n_genes_measured == 0
        assert empty_summary.search_summary.provenance.evidence_tier == "virtual_cell_gpu"

        # 3. Sync wrappers inside active event loop MUST raise clear RuntimeError
        with pytest.raises(RuntimeError, match="simulate_async"):
            client.simulate(spec, predictor=mock_pred)  # type: ignore[arg-type]

        res = client.reverse(
            pack="sim_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
        )
        cand_id = res.results[0].perturbation_id
        with pytest.raises(RuntimeError, match="explain_async"):
            client.explain(res, candidate_id=cand_id, enrichment_provider="enrichr")

        # Pure offline sync explain still works cleanly inside an active loop
        offline_expl = client.explain(res, candidate_id=cand_id, enrichment_provider="offline")
        assert offline_expl.provenance.air_gapped is True


# ----------------------------------------------------------------------
# 7. Ajuste #4: export_report Rejects Payloads Without Real ProvenanceBlockV2
# ----------------------------------------------------------------------


def test_ajuste_4_export_report_rejects_missing_provenance(tmp_path: Path) -> None:
    """``export_report`` refuses raw dicts or payloads lacking a valid ``ProvenanceBlockV2``."""
    out_html = tmp_path / "should_not_exist.html"

    with pytest.raises(ValueError, match="ProvenanceBlockV2"):
        pc.export_report({"results": []}, out_html)  # type: ignore[arg-type]

    # Constructed v2 object with provenance=None MUST be rejected (no synthetic fabrication)
    bad_payload = ScreeningResponseV2.model_construct(
        mode="mode_b_reversal",
        query_summary="broken",
        results=[],
        confidence=QueryConfidence(
            status="abstain",
            reasons=["low_gene_overlap"],
            advisory_note="broken",
        ),
        n_genes_input=0,
        n_genes_measured=0,
        provenance=None,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="ProvenanceBlockV2"):
        pc.export_report(bad_payload, out_html)

    assert not out_html.exists()
    # Verify module-level lazy export parity
    assert pc.PhenoCel is sdk_mod.PhenoCel


def test_sync_explain_repeated_external_closes_owned_client(tmp_path: Path) -> None:
    """Repeated sync ``explain()`` calls with opt-in enrichment cleanly close owned async client."""
    pack_root = tmp_path / "packs_sync_ext"
    _, data = _build_pack_on_disk(pack_root, pack_id="sync_ext_pack")

    with PhenoCel(pack_root=pack_root, offline=True) as client:
        res = client.reverse(
            pack="sync_ext_pack",
            up_genes=data["sig_up_genes"],
            down_genes=data["sig_down_genes"],
        )
        cid = res.results[0].perturbation_id
        e1 = client.explain(res, candidate_id=cid, enrichment_provider="enrichr")
        assert client._enrichment_client is None
        e2 = client.explain(res, candidate_id=cid, include_literature=True)
        assert client._enrichment_client is None
        assert e1.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
        assert e2.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
