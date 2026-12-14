"""Integration tests for PhenoCel v0.2 Typer CLI (``phenocel.cli``).

Covers:
- Root ``--help`` command inventory (``pack``, ``search``, ``reverse``, ``target``,
  ``explain``, ``simulate``, ``export-report``, ``serve-mcp``, ``index``)
- ``pack list`` (including ``--allow-non-commercial`` gating for ``academic_nc``),
  ``pack inspect``, and ``pack build``
- Pack v2 ``search`` (JSON + table), ``reverse`` (DESeq2 CSV + ``--indication oncology``),
  ``target`` (Mode C + Tara basal), and ``explain`` (air-gapped offline default)
- Ajuste #2 (Tara zero silent substitution): missing ``--pack``/``--context`` or
  conflicting ``--pack`` + ``--context`` exit strictly with code ``2``
- ``export-report`` from v0.2 JSON payload -> ``ExportReportResponseV2`` + UTF-8 LF HTML
"""

from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import phenocel as pc
from phenocel.cli import app
from phenocel.functional import load_bundled_collection
from phenocel.io import LoadedDETable, NonFiniteAudit
from phenocel.packs import CellLineStatsLayer, PackPerturbationInput, ViabilityRowInput
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE_V2,
    ExplainMatchResponseV2,
    ExportReportResponseV2,
    IdMappingReport,
    PackListResponse,
    ScreeningResponseV2,
)
from phenocel.scoring import SZALAI_PROLIF_DOWN, SZALAI_STRESS_UP

runner = CliRunner()


def _create_cli_test_pack(
    pack_root: Path,
    *,
    pack_id: str = "cli_v2_pack",
    license_tier: str = "commercial_safe",
) -> tuple[list[str], list[str]]:
    """Build a synthetic Pack v2 with hooks, viability, basal expression, and cell lines."""
    rng = np.random.default_rng(202607)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchor_genes = [
        "MTOR",
        "EGFR",
        "CD274",
        "TP53",
        "ABL1",
        "MYC",
        "BCL2",
        "STAT3",
        *SZALAI_STRESS_UP,
        *SZALAI_PROLIF_DOWN,
    ]
    genes: list[str] = []
    seen: set[str] = set()
    for g in [*anchor_genes, *pw_genes]:
        if g not in seen:
            seen.add(g)
            genes.append(g)
        if len(genes) >= 140:
            break

    n_genes = len(genes)
    n_rows = 20
    de = rng.normal(0.0, 0.45, size=(n_rows, n_genes)).astype(np.float32)

    sig_up_idx = list(range(16, 34))
    sig_down_idx = list(range(34, 52))
    sig_up = [genes[i] for i in sig_up_idx]
    sig_down = [genes[i] for i in sig_down_idx]

    # Row 0: strong reverser + strong MTOR down modulator
    de[0, sig_up_idx] = -3.8
    de[0, sig_down_idx] = 3.8
    de[0, genes.index("MTOR")] = -2.5
    # Row 1: analog reverser
    de[1, sig_up_idx] = -3.1
    de[1, sig_down_idx] = 3.1
    de[1, genes.index("MTOR")] = -1.7
    # Row 2: pan-cytotoxic reverser
    de[2, sig_up_idx] = -4.0
    de[2, sig_down_idx] = 4.0
    for g in SZALAI_STRESS_UP:
        de[2, genes.index(g)] = 5.2
    for g in SZALAI_PROLIF_DOWN:
        de[2, genes.index(g)] = -4.6
    # Row 3: CRISPR MTOR knockdown
    de[3, sig_up_idx] = -3.4
    de[3, sig_down_idx] = 3.4
    de[3, genes.index("MTOR")] = -2.9

    measured_mask = np.isfinite(de)
    basal_mean = np.full(n_genes, 2.0, dtype=np.float32)
    basal_frac = np.full(n_genes, 0.6, dtype=np.float32)
    basal_mask = np.ones(n_genes, dtype=np.bool_)
    basal_mean[genes.index("TP53")] = np.nan
    basal_frac[genes.index("TP53")] = np.nan
    basal_mask[genes.index("TP53")] = False

    pert_ids: list[str] = []
    perts: list[PackPerturbationInput] = []
    for i in range(n_rows):
        if i == 0:
            pid = "CLI_CMPD_RAPA"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="RapamycinAnalog",
                    modality="small_molecule",
                    dose_um=1.0,
                    moa="mTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                )
            )
        elif i == 1:
            pid = "CLI_CMPD_EVERO"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="EverolimusAnalog",
                    modality="small_molecule",
                    dose_um=1.0,
                    moa="mTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                )
            )
        elif i == 2:
            pid = "CLI_CMPD_TOX"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="CytotoxicAgent",
                    modality="small_molecule",
                    dose_um=10.0,
                    moa="Pan-cytotoxic",
                    clinical_phase="Preclinical",
                )
            )
        elif i == 3:
            pid = "CLI_CRISPR_MTOR"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name="MTOR",
                    modality="crispr_knockdown",
                    known_targets=("MTOR",),
                )
            )
        else:
            pid = f"CLI_BG_{i:02d}"
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name=f"BgDrug_{i:02d}",
                    modality="small_molecule",
                    dose_um=1.0,
                    clinical_phase="Preclinical",
                )
            )
        pert_ids.append(pid)

    cell_lines = ("LUNG_A549", "BREAST_MCF7")
    g_sub = 90
    pert_line_measured = np.ones((n_rows, len(cell_lines)), dtype=np.bool_)
    pair_p: list[int] = []
    pair_l: list[int] = []
    pair_de: list[np.ndarray] = []
    for r in range(n_rows):
        for li in range(len(cell_lines)):
            pair_p.append(r)
            pair_l.append(li)
            pair_de.append((de[r, :g_sub] + rng.normal(0.0, 0.05, size=g_sub)).astype(np.float16))

    cl_stats = CellLineStatsLayer(
        cell_lines=cell_lines,
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=np.asarray(pair_p, dtype=np.int32),
        pair_line_idx=np.asarray(pair_l, dtype=np.int32),
        pair_de=np.stack(pair_de, axis=0),
        line_gene_indices=np.arange(g_sub, dtype=np.int32),
    )

    viability_rows: list[ViabilityRowInput] = [
        ViabilityRowInput(viability_status="not_measured") for _ in range(n_rows)
    ]
    viability_rows[0] = ViabilityRowInput(
        viability_status="measured",
        experimental_source="emeraldbay_5d",
        viability_score=0.91,
        selectivity_index=0.12,
    )
    viability_rows[2] = ViabilityRowInput(
        viability_status="measured",
        experimental_source="emeraldbay_5d",
        viability_score=0.10,
        selectivity_index=0.04,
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
            n_nan=0,
            n_pos_inf=0,
            n_neg_inf=0,
            n_reclassified_to_not_measured=0,
            affected_genes={},
        ),
        warnings=(),
    )

    pc.build_pack(
        de_table,
        pack_id=pack_id,
        version="0.1.0",
        pack_root=pack_root,
        license_tier=license_tier,
        upstream_license="CC0-1.0" if license_tier == "commercial_safe" else "CC-BY-NC-4.0",
        attribution="CLI V2-S6 Integration Fixture",
        perturbations=perts,
        cell_lines=cell_lines,
        doses_um=(1.0, 10.0),
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cl_stats,
        viability_rows=viability_rows,
        compute_hooks=True,
        overwrite=True,
    )
    return sig_up, sig_down


def test_cli_help_lists_all_v2_commands() -> None:
    """``phenocel --help`` exposes all v0.2 canonical root commands and subgroups."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    expected_commands = (
        "pack",
        "search",
        "reverse",
        "target",
        "explain",
        "simulate",
        "export-report",
        "serve-mcp",
        "index",
    )
    for cmd in expected_commands:
        assert cmd in result.output, f"Missing command {cmd!r} in --help:\n{result.output}"


def test_cli_pack_list_inspect_build_and_nc_gating(tmp_path: Path) -> None:
    """Tests ``pack list`` (with NC gating), ``pack inspect``, and ``pack build``."""
    pack_root = tmp_path / "packs"
    _create_cli_test_pack(pack_root, pack_id="comm_cli", license_tier="commercial_safe")
    _create_cli_test_pack(pack_root, pack_id="nc_cli", license_tier="academic_nc")

    # 1. pack list default (excludes academic_nc)
    res_list = runner.invoke(
        app,
        ["pack", "list", "--pack-root", str(pack_root), "--offline", "--no-remote", "--json"],
    )
    assert res_list.exit_code == 0, res_list.output
    parsed_list = PackListResponse.model_validate_json(res_list.output)
    assert [p.pack_id for p in parsed_list.packs] == ["comm_cli"]
    assert parsed_list.allow_non_commercial is False

    # 2. pack list --allow-non-commercial includes academic_nc
    res_list_nc = runner.invoke(
        app,
        [
            "pack",
            "list",
            "--pack-root",
            str(pack_root),
            "--offline",
            "--no-remote",
            "--allow-non-commercial",
            "--json",
        ],
    )
    assert res_list_nc.exit_code == 0, res_list_nc.output
    parsed_list_nc = PackListResponse.model_validate_json(res_list_nc.output)
    assert {p.pack_id for p in parsed_list_nc.packs} == {"comm_cli", "nc_cli"}
    assert parsed_list_nc.allow_non_commercial is True

    # 3. pack inspect blocked for academic_nc without opt-in -> exit code 2
    res_nc_blocked = runner.invoke(
        app,
        ["pack", "inspect", "nc_cli", "--pack-root", str(pack_root), "--offline", "--json"],
    )
    assert res_nc_blocked.exit_code == 2

    # 4. pack inspect commercial_safe succeeds in JSON and table formats
    res_inspect = runner.invoke(
        app,
        ["pack", "inspect", "comm_cli", "--pack-root", str(pack_root), "--offline", "--json"],
    )
    assert res_inspect.exit_code == 0, res_inspect.output
    info = json.loads(res_inspect.output)
    assert info["pack_id"] == "comm_cli"
    assert info["license_tier"] == "commercial_safe"
    assert info["n_perturbations"] == 20

    # 5. pack build from multi-perturbation scanpy DE CSV into explicit --output-dir
    de_csv = tmp_path / "cli_build_input.csv"
    de_csv.write_text(
        "group,names,scores,logfoldchanges,pvals,pvals_adj\n"
        "COMP_X,MTOR,-6.5,-1.8,1e-6,1e-5\n"
        "COMP_X,EGFR,5.1,1.4,1e-5,1e-4\n"
        "COMP_Y,MTOR,3.2,0.9,1e-3,1e-2\n"
        "COMP_Y,EGFR,-4.0,-1.1,1e-4,1e-3\n",
        encoding="utf-8",
        newline="\n",
    )
    built_dir = tmp_path / "built_pack_out"
    res_build = runner.invoke(
        app,
        [
            "pack",
            "build",
            str(de_csv),
            "--pack-id",
            "built_from_cli",
            "--output-dir",
            str(built_dir),
            "--json",
        ],
    )
    assert res_build.exit_code == 0, res_build.output
    build_payload = json.loads(res_build.output)
    assert build_payload["pack_id"] == "built_from_cli"
    assert build_payload["n_perturbations"] == 2
    assert build_payload["n_genes"] == 2
    assert (built_dir / "manifest.json").is_file()


def test_cli_search_reverse_target_explain_and_export_report_v2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end air-gapped CLI flow across search, reverse, target, explain, and export-report."""
    pack_root = tmp_path / "packs"
    sig_up, sig_down = _create_cli_test_pack(pack_root, pack_id="e2e_cli_pack")

    # Lock outbound sockets during all default air-gapped CLI commands
    def _forbid_socket(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Outbound socket forbidden during air-gapped CLI execution")

    monkeypatch.setattr(socket, "socket", _forbid_socket)

    # 1. search --json and --format table
    res_search_json = runner.invoke(
        app,
        [
            "search",
            "--pack",
            "e2e_cli_pack",
            "--perturbation-id",
            "CLI_CMPD_RAPA",
            "--pack-root",
            str(pack_root),
            "--offline",
            "--json",
        ],
    )
    assert res_search_json.exit_code == 0, res_search_json.output
    parsed_search = ScreeningResponseV2.model_validate_json(res_search_json.output)
    assert parsed_search.mode == "mode_a_phenocopy"
    assert parsed_search.provenance.air_gapped is True
    assert len(parsed_search.results) >= 1

    res_search_table = runner.invoke(
        app,
        [
            "search",
            "--pack",
            "e2e_cli_pack",
            "--perturbation-id",
            "CLI_CMPD_RAPA",
            "--pack-root",
            str(pack_root),
            "--offline",
            "--format",
            "table",
        ],
    )
    assert res_search_table.exit_code == 0, res_search_table.output
    assert "PhenoCel v0.2 Screening" in res_search_table.output
    assert "e2e_cli_pack" in res_search_table.output

    # 2. reverse --signature-file <deseq2.csv> --indication oncology --json
    deseq_csv = tmp_path / "cli_deseq2.csv"
    lines = ['"","baseMean","log2FoldChange","lfcSE","stat","pvalue","padj"']
    lines += [f'"{g}",250.0,3.4,0.2,10.0,1e-8,1e-6' for g in sig_up]
    lines += [f'"{g}",240.0,-3.4,0.2,-10.0,1e-8,1e-6' for g in sig_down]
    deseq_csv.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    res_rev = runner.invoke(
        app,
        [
            "reverse",
            "--pack",
            "e2e_cli_pack",
            "--signature-file",
            str(deseq_csv),
            "--pack-root",
            str(pack_root),
            "--indication",
            "oncology",
            "--offline",
            "--json",
        ],
    )
    assert res_rev.exit_code == 0, res_rev.output
    parsed_rev = ScreeningResponseV2.model_validate_json(res_rev.output)
    assert parsed_rev.mode == "mode_b_reversal"
    assert parsed_rev.provenance.indication_context == "oncology"
    assert parsed_rev.provenance.air_gapped is True
    assert len(parsed_rev.results) >= 1

    # 3. target --gene MTOR --direction down --json
    res_tgt = runner.invoke(
        app,
        [
            "target",
            "--pack",
            "e2e_cli_pack",
            "--gene",
            "MTOR",
            "--gene",
            "TP53",
            "--direction",
            "down",
            "--pack-root",
            str(pack_root),
            "--allow-low-signal",
            "--offline",
            "--json",
        ],
    )
    assert res_tgt.exit_code == 0, res_tgt.output
    parsed_tgt = ScreeningResponseV2.model_validate_json(res_tgt.output)
    assert parsed_tgt.mode == "mode_c_target_modulation"
    basal_map = {b.gene: b for b in parsed_tgt.target_basal_summaries}
    assert basal_map["MTOR"].basal_status == "measured"
    assert basal_map["TP53"].basal_status == "not_measured"

    # 4. explain --pack ... --candidate-id ... --up ... --down ... --json (default offline)
    cand_id = parsed_rev.results[0].perturbation_id
    res_expl = runner.invoke(
        app,
        [
            "explain",
            "--pack",
            "e2e_cli_pack",
            "--candidate-id",
            cand_id,
            "--up",
            ",".join(sig_up),
            "--down",
            ",".join(sig_down),
            "--pack-root",
            str(pack_root),
            "--offline",
            "--json",
        ],
    )
    assert res_expl.exit_code == 0, res_expl.output
    parsed_expl = ExplainMatchResponseV2.model_validate_json(res_expl.output)
    assert parsed_expl.candidate.perturbation_id == cand_id
    assert parsed_expl.provenance.air_gapped is True
    assert parsed_expl.third_party_privacy_notice is None

    # 5. export-report --input <v2_json> --output <out.html> --json
    v2_json_path = tmp_path / "v2_reverse.json"
    v2_json_path.write_text(res_rev.output, encoding="utf-8", newline="\n")
    out_html = tmp_path / "cli_v2_report.html"
    report_title = "CLI V2-S6 Screening Report"

    res_exp = runner.invoke(
        app,
        [
            "export-report",
            "--input",
            str(v2_json_path),
            "--output",
            str(out_html),
            "--title",
            report_title,
            "--json",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    parsed_exp = ExportReportResponseV2.model_validate_json(res_exp.output)
    assert parsed_exp.title == report_title
    assert Path(parsed_exp.output_path).is_file()
    raw_html = Path(parsed_exp.output_path).read_bytes()
    assert b"\r" not in raw_html, "Exported HTML must have pure LF newlines"
    html_text = raw_html.decode("utf-8")
    assert report_title in html_text
    assert RESEARCH_USE_ONLY_NOTICE_V2 in html_text or "Research Use Only" in html_text


def test_cli_ajuste_2_tara_zero_silent_substitution() -> None:
    """Omitting ``--pack``/``--context`` or passing both MUST exit 2 with actionable guidance."""
    # Neither --pack nor --context/--index-root -> exit code 2
    res_search = runner.invoke(app, ["search", "--gene", "ABL1"])
    assert res_search.exit_code == 2, res_search.output
    assert "--pack" in res_search.output
    assert "phenocel pack list" in res_search.output

    res_reverse = runner.invoke(app, ["reverse", "--up", "TP53"])
    assert res_reverse.exit_code == 2, res_reverse.output
    assert "--pack" in res_reverse.output
    assert "phenocel pack list" in res_reverse.output

    res_target = runner.invoke(app, ["target", "--gene", "TP53"])
    assert res_target.exit_code == 2, res_target.output
    assert "--pack" in res_target.output
    assert "phenocel pack list" in res_target.output

    # Conflicting both --pack and --context -> exit code 2
    res_both_search = runner.invoke(
        app,
        ["search", "--pack", "mypack", "--context", "k562_aligned", "--gene", "ABL1"],
    )
    assert res_both_search.exit_code == 2, res_both_search.output
    assert "not both" in res_both_search.output

    res_both_reverse = runner.invoke(
        app,
        ["reverse", "--pack", "mypack", "--context", "tahoe_solid", "--up", "TP53"],
    )
    assert res_both_reverse.exit_code == 2, res_both_reverse.output

    res_both_target = runner.invoke(
        app,
        ["target", "--pack", "mypack", "--context", "tahoe_solid", "--gene", "TP53"],
    )
    assert res_both_target.exit_code == 2, res_both_target.output

    # Conflicting --pack + --index-root OR --context + --pack-root -> exit code 2 (BLOCK #1)
    res_pack_idx = runner.invoke(
        app,
        ["search", "--pack", "mypack", "--index-root", "some_dir", "--gene", "ABL1"],
    )
    assert res_pack_idx.exit_code == 2, res_pack_idx.output
    assert "not both" in res_pack_idx.output

    res_ctx_packroot = runner.invoke(
        app,
        ["search", "--context", "k562_aligned", "--pack-root", "some_dir", "--gene", "ABL1"],
    )
    assert res_ctx_packroot.exit_code == 2, res_ctx_packroot.output

    res_sim_pack_idx = runner.invoke(
        app,
        ["simulate", "--pack", "mypack", "--index-root", "some_dir", "--drug-name", "X"],
    )
    assert res_sim_pack_idx.exit_code == 2, res_sim_pack_idx.output


def test_cli_v2_exit_code_1_on_missing_pack_and_deseq2_explain(tmp_path: Path) -> None:
    """Missing packs exit 1 (WARN #2) and explain --signature-file accepts DESeq2 NA (WARN #3)."""
    # WARN #2: Missing pack in offline mode MUST exit 1 (operational error, not validation 2)
    res_missing = runner.invoke(
        app,
        [
            "search",
            "--pack",
            "does_not_exist_pack",
            "--perturbation-id",
            "X",
            "--pack-root",
            str(tmp_path / "empty_packs"),
            "--offline",
        ],
    )
    assert res_missing.exit_code == 1, res_missing.output

    # WARN #3: explain --signature-file with DESeq2 CSV containing NA & alias (PDL1 -> CD274)
    pack_root = tmp_path / "packs_explain"
    sig_up, sig_down = _create_cli_test_pack(pack_root, pack_id="explain_deseq_pack")
    deseq_csv = tmp_path / "explain_deseq2_na.csv"
    rows = ['"","baseMean","log2FoldChange","lfcSE","stat","pvalue","padj"']
    rows += [f'"{g}",250.0,3.2,0.2,9.5,1e-7,1e-5' for g in sig_up]
    rows += [f'"{g}",240.0,-3.2,0.2,-9.5,1e-7,1e-5' for g in sig_down]
    rows.append('"PDL1",100.0,NA,NA,NA,NA,NA')
    deseq_csv.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    res_exp = runner.invoke(
        app,
        [
            "explain",
            "--pack",
            "explain_deseq_pack",
            "--candidate-id",
            "CLI_CMPD_RAPA",
            "--signature-file",
            str(deseq_csv),
            "--pack-root",
            str(pack_root),
            "--offline",
            "--json",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    parsed = ExplainMatchResponseV2.model_validate_json(res_exp.output)
    assert parsed.candidate.perturbation_id == "CLI_CMPD_RAPA"
    assert parsed.provenance.air_gapped is True
