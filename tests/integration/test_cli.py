"""Integration tests for the PhenoCel Typer CLI (6 root commands + index subgroup)."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import phenocel.cli as cli_mod
from phenocel.index import ContextIndex, IndexRegistry
from phenocel.inference import InferenceCache, NullBackend
from phenocel.mcp.service import PhenoCelService
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE,
    ExportReportResponse,
    ScreeningResponse,
    SimulationResponse,
)

from .conftest import (
    MockStage1Backend,
    make_assets_provider_for_vocab,
    make_stub_report_renderer,
)

runner = CliRunner()


def test_cli_root_help_lists_six_canonical_commands_and_index() -> None:
    """Verify exact 6 canonical root commands plus thin ``index`` subgroup in root help."""
    res = runner.invoke(cli_mod.app, ["--help"])
    assert res.exit_code == 0
    for cmd in ("search", "reverse", "target", "simulate", "serve-mcp", "export-report", "index"):
        assert cmd in res.stdout
    assert "\x1b[" not in res.stdout


def test_cli_search_table_json_and_error_codes(integration_indices_root: Path) -> None:
    """Verify ``phenocel search`` in table/json formats plus exit codes 0, 1, and 2."""
    # Success JSON (Mode A CRISPR -> Drug in k562_aligned).
    res_json = runner.invoke(
        cli_mod.app,
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "k562_aligned",
            "--top-k",
            "5",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_json.exit_code == 0, res_json.stderr
    assert "\x1b[" not in res_json.stdout
    parsed = ScreeningResponse.model_validate_json(res_json.stdout)
    assert parsed.mode == "mode_a_phenocopy"
    assert parsed.results[0].name == "drug-00"
    assert parsed.candidate_diagnostics[0].smiles_canonical is not None
    assert parsed.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE

    # Success human table.
    res_table = runner.invoke(
        cli_mod.app,
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "k562_aligned",
            "--top-k",
            "3",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "table",
        ],
    )
    assert res_table.exit_code == 0
    assert "drug-00" in res_table.stdout
    assert "Provenance:" in res_table.stdout
    assert "Research-Use-Only:" in res_table.stdout

    # Validation error (exit code 2): CRISPR gene in tahoe_solid.
    res_bad = runner.invoke(
        cli_mod.app,
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(integration_indices_root),
            "--offline",
        ],
    )
    assert res_bad.exit_code == 2
    assert "k562_aligned" in res_bad.stderr

    # Operational error (exit code 1): missing index in offline mode.
    empty_root = integration_indices_root / "does_not_exist"
    res_missing = runner.invoke(
        cli_mod.app,
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "k562_aligned",
            "--index-root",
            str(empty_root),
            "--offline",
        ],
    )
    assert res_missing.exit_code == 1
    assert "offline mode" in res_missing.stderr.lower()


def test_cli_reverse_inline_and_signature_files_json_tsv(
    integration_indices_root: Path,
    integration_tahoe_index: ContextIndex,
    tmp_path: Path,
) -> None:
    """Verify ``phenocel reverse`` with --up/--down and --signature-file (JSON & TSV)."""
    cols0, vals0 = integration_tahoe_index.stage1_row(0)
    up_genes = [
        integration_tahoe_index.gene_vocab[int(c)]
        for c, v in zip(cols0, vals0, strict=True)
        if v > 0
    ][:15]
    down_genes = [
        integration_tahoe_index.gene_vocab[int(c)]
        for c, v in zip(cols0, vals0, strict=True)
        if v < 0
    ][:15]

    # Inline comma-separated --up / --down.
    res_inline = runner.invoke(
        cli_mod.app,
        [
            "reverse",
            "--up",
            ",".join(up_genes),
            "--down",
            ",".join(down_genes),
            "--context",
            "tahoe_solid",
            "--top-k",
            "5",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_inline.exit_code == 0, res_inline.stderr
    parsed_inline = ScreeningResponse.model_validate_json(res_inline.stdout)
    assert parsed_inline.results[0].name == "drug-02"
    assert parsed_inline.results[0].tau_score < 0.0

    # JSON signature file (up_genes/down_genes).
    sig_json = tmp_path / "disease_sig.json"
    sig_json.write_text(
        json.dumps({"up_genes": up_genes, "down_genes": down_genes}),
        encoding="utf-8",
        newline="\n",
    )
    res_json_file = runner.invoke(
        cli_mod.app,
        [
            "reverse",
            "--signature-file",
            str(sig_json),
            "--context",
            "tahoe_solid",
            "--top-k",
            "5",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_json_file.exit_code == 0, res_json_file.stderr
    parsed_jf = ScreeningResponse.model_validate_json(res_json_file.stdout)
    assert parsed_jf.results[0].name == "drug-02"

    # TSV signature file (gene\tlfc with header).
    sig_tsv = tmp_path / "disease_lfc.tsv"
    tsv_lines = ["gene\tlfc"]
    tsv_lines.extend(f"{g}\t2.5" for g in up_genes)
    tsv_lines.extend(f"{g}\t-2.5" for g in down_genes)
    sig_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8", newline="\n")

    res_tsv = runner.invoke(
        cli_mod.app,
        [
            "reverse",
            "--signature-file",
            str(sig_tsv),
            "--context",
            "tahoe_solid",
            "--top-k",
            "5",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_tsv.exit_code == 0, res_tsv.stderr
    parsed_tsv = ScreeningResponse.model_validate_json(res_tsv.stdout)
    assert parsed_tsv.diagnostics.query_origin == "external_lfc"
    assert parsed_tsv.results[0].name == "drug-02"

    # Malformed TSV -> exit code 2.
    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("gene\tlfc\nEGFR\tnot_a_number\n", encoding="utf-8", newline="\n")
    res_bad = runner.invoke(
        cli_mod.app,
        [
            "reverse",
            "--signature-file",
            str(bad_tsv),
            "--index-root",
            str(integration_indices_root),
            "--offline",
        ],
    )
    assert res_bad.exit_code == 2
    assert "non-numeric" in res_bad.stderr.lower()


def test_cli_target_mode_c_zero_negative_lfc_warning_and_up(
    integration_indices_root: Path,
) -> None:
    """Verify ``phenocel target`` Mode C emits Zero-GPU n_negative_lfc_rows==0 warning."""
    # GPNMB down -> 0 negative LFC rows warning in JSON and table.
    res_down = runner.invoke(
        cli_mod.app,
        [
            "target",
            "--gene",
            "GPNMB",
            "--direction",
            "down",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_down.exit_code == 0, res_down.stderr
    parsed = ScreeningResponse.model_validate_json(res_down.stdout)
    assert parsed.results == []
    assert parsed.target_basal_summaries[0].n_negative_lfc_rows == 0
    assert parsed.target_basal_summaries[0].warning is not None
    assert "0 negative Stage 2 LFC rows" in parsed.target_basal_summaries[0].warning
    assert any("GPNMB" in w for w in parsed.warnings)

    res_table = runner.invoke(
        cli_mod.app,
        [
            "target",
            "--gene",
            "GPNMB",
            "--direction",
            "down",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "table",
        ],
    )
    assert res_table.exit_code == 0
    assert "Target Basal & Catalog LFC Summary:" in res_table.stdout
    assert "neg_rows=0/" in res_table.stdout
    assert "Warnings:" in res_table.stdout

    # GPNMB up -> drug-05 ranked #1.
    res_up = runner.invoke(
        cli_mod.app,
        [
            "target",
            "--gene",
            "GPNMB",
            "--direction",
            "up",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_up.exit_code == 0
    parsed_up = ScreeningResponse.model_validate_json(res_up.stdout)
    assert parsed_up.results[0].name == "drug-05"


def test_cli_simulate_null_backend_and_mocked_backend(
    integration_indices_root: Path,
    integration_tahoe_index: ContextIndex,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify ``phenocel simulate`` with NullBackend (exit 1) and mocked live backend (exit 0)."""
    # 1) NullBackend -> exit code 1 with actionable message.
    monkeypatch.setattr(
        cli_mod,
        "_build_service",
        lambda **kw: PhenoCelService(
            registry=IndexRegistry(root=integration_indices_root, offline=True),
            backend=NullBackend(),
            offline=True,
        ),
    )
    res_null = runner.invoke(
        cli_mod.app,
        [
            "simulate",
            "--modality",
            "small_molecule",
            "--context",
            "tahoe_solid",
            "--drug-name",
            "NovelX",
            "--smiles",
            "CCO",
            "--concentration-um",
            "0.5",
            "--n-repeats",
            "2",
        ],
    )
    assert res_null.exit_code == 1
    assert "PHENOCEL_REMOTE_URL" in res_null.stderr

    # 2) Mocked live backend with --search-index -> exit code 0, valid SimulationResponse JSON.
    vocab = integration_tahoe_index.gene_vocab
    stage1_text = " ".join([f"+{g}" for g in vocab[:20]] + [f"-{g}" for g in vocab[20:40]])
    mock_backend = MockStage1Backend([stage1_text], quantization="bf16")
    inf_cache = InferenceCache(path=tmp_path / "cli_sim_cache.sqlite")
    monkeypatch.setattr(
        cli_mod,
        "_build_service",
        lambda **kw: PhenoCelService(
            registry=IndexRegistry(root=integration_indices_root, offline=True),
            backend=mock_backend,
            inference_cache=inf_cache,
            assets_provider=make_assets_provider_for_vocab(vocab, seed=11),
            offline=True,
        ),
    )
    res_ok = runner.invoke(
        cli_mod.app,
        [
            "simulate",
            "--modality",
            "small_molecule",
            "--context",
            "tahoe_solid",
            "--drug-name",
            "NovelX",
            "--smiles",
            "CCO",
            "--concentration-um",
            "0.5",
            "--n-repeats",
            "2",
            "--search-index",
            "--top-k",
            "3",
            "--format",
            "json",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stderr
    sim_resp = SimulationResponse.model_validate_json(res_ok.stdout)
    assert sim_resp.prediction.provenance.domain_status == "zero_shot_OOD"
    assert sim_resp.search_results is not None
    assert sim_resp.cache_misses == 2

    # 3) Table output with --search-index preserves simulation warnings & triggered genes (WARN-7).
    warn_backend = MockStage1Backend(
        ["+DDIT3 +GDF15 +ATF3 +CDKN1A -MKI67 -TOP2A " + stage1_text],
        quantization="nf4",
        precision_warning="Quantized nf4 simulation advisory.",
    )
    monkeypatch.setattr(
        cli_mod,
        "_build_service",
        lambda **kw: PhenoCelService(
            registry=IndexRegistry(root=integration_indices_root, offline=True),
            backend=warn_backend,
            inference_cache=InferenceCache(path=tmp_path / "cli_sim_warn_cache.sqlite"),
            assets_provider=make_assets_provider_for_vocab(vocab, seed=11),
            offline=True,
        ),
    )
    res_tbl = runner.invoke(
        cli_mod.app,
        [
            "simulate",
            "--modality",
            "small_molecule",
            "--context",
            "tahoe_solid",
            "--drug-name",
            "WarnDrug",
            "--smiles",
            "CCO",
            "--concentration-um",
            "0.5",
            "--n-repeats",
            "1",
            "--search-index",
            "--top-k",
            "3",
            "--format",
            "table",
        ],
    )
    assert res_tbl.exit_code == 0, res_tbl.stderr
    assert "Simulation Warnings:" in res_tbl.stdout
    assert "Quantized nf4 simulation advisory." in res_tbl.stdout


def test_cli_serve_mcp_mocked_and_missing_fastmcp(
    integration_indices_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``phenocel serve-mcp`` dispatches cleanly and returns exit 2 without fastmcp."""
    import phenocel.mcp.server as server_mod

    dispatched: list[dict[str, Any]] = []
    aclose_calls: list[bool] = []
    orig_build = cli_mod._build_service

    def _tracked_build(**kw: Any) -> PhenoCelService:
        svc = orig_build(**kw)
        orig_aclose = svc.aclose

        async def _wrapped_aclose() -> None:
            aclose_calls.append(True)
            await orig_aclose()

        monkeypatch.setattr(svc, "aclose", _wrapped_aclose)
        return svc

    monkeypatch.setattr(cli_mod, "_build_service", _tracked_build)
    monkeypatch.setattr(
        server_mod,
        "run_server",
        lambda **kwargs: dispatched.append(kwargs),
    )
    res_ok = runner.invoke(
        cli_mod.app,
        [
            "serve-mcp",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--path",
            "/mcp",
            "--index-root",
            str(integration_indices_root),
            "--offline",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stderr
    assert len(dispatched) == 1
    assert dispatched[0]["transport"] == "streamable-http"
    assert dispatched[0]["port"] == 8765
    assert dispatched[0]["show_banner"] is False
    # WARN-6: async shutdown runs service.aclose() to avoid leaking httpx.AsyncClient.
    assert len(aclose_calls) == 1

    # Also verify phenocel-mcp main() invokes service.aclose() on shutdown (WARN-6).
    main_aclose_calls: list[bool] = []
    orig_svc_aclose = PhenoCelService.aclose

    async def _tracked_cls_aclose(self: PhenoCelService) -> None:
        main_aclose_calls.append(True)
        await orig_svc_aclose(self)

    monkeypatch.setattr(PhenoCelService, "aclose", _tracked_cls_aclose)
    server_mod.main(["--index-root", str(integration_indices_root), "--offline"])
    assert len(main_aclose_calls) == 1

    # Missing fastmcp -> exit code 2.
    def _raise_missing(**_kwargs: Any) -> None:
        raise ImportError(
            'FastMCP is not installed. Install MCP support with: pip install "phenocel[mcp]"'
        )

    monkeypatch.setattr(server_mod, "run_server", _raise_missing)
    res_missing = runner.invoke(cli_mod.app, ["serve-mcp", "--transport", "stdio", "--offline"])
    assert res_missing.exit_code == 2
    assert "phenocel[mcp]" in res_missing.stderr


def test_cli_export_report_without_and_with_renderer(
    integration_indices_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify ``phenocel export-report`` real HTML E2E, custom renderer, and S4B exit code 2."""
    # Generate a real ScreeningResponse JSON input via CLI first.
    res_search = runner.invoke(
        cli_mod.app,
        [
            "search",
            "--gene",
            "ABL1",
            "--context",
            "k562_aligned",
            "--top-k",
            "3",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_search.exit_code == 0
    screening = ScreeningResponse.model_validate_json(res_search.stdout)
    in_json = tmp_path / "screening.json"
    in_json.write_text(res_search.stdout, encoding="utf-8", newline="\n")

    # Generate a real offline ExplainMatchResponse JSON file to embed via --explanation.
    svc_explain = PhenoCelService(
        registry=IndexRegistry(root=integration_indices_root, offline=True),
        offline=True,
    )
    try:
        explained = asyncio.run(
            svc_explain.explain_match(
                candidate_id=screening.results[0].name,
                gene_symbol="ABL1",
                context_id="k562_aligned",
                enrichment_provider="enrichr",
                include_literature=True,
            )
        )
    finally:
        svc_explain.close()
    explain_json = tmp_path / "explain.json"
    explain_json.write_text(explained.model_dump_json(indent=2), encoding="utf-8", newline="\n")

    # 1) Default real HTML export E2E without stub (with --explanation embedded).
    real_html = tmp_path / "real_dossier.html"
    res_real = runner.invoke(
        cli_mod.app,
        [
            "export-report",
            "--input",
            str(in_json),
            "--explanation",
            str(explain_json),
            "--output",
            str(real_html),
            "--title",
            "Real CLI Explained Dossier",
            "--format",
            "json",
        ],
    )
    assert res_real.exit_code == 0, res_real.stderr
    exported_real = ExportReportResponse.model_validate_json(res_real.stdout)
    assert Path(exported_real.output_path) == real_html
    assert exported_real.n_results == len(screening.results)
    assert exported_real.context_id == "k562_aligned"
    assert exported_real.provenance_summary["model_id"] == "google/cellgemma-e4b"
    assert exported_real.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE
    assert real_html.is_file()
    raw_real = real_html.read_bytes()
    assert b"\r\n" not in raw_real
    text_real = raw_real.decode("utf-8")
    assert "Real CLI Explained Dossier" in text_real
    assert RESEARCH_USE_ONLY_NOTICE in text_real
    assert "google/cellgemma-e4b" in text_real
    assert "string-db.org/cgi/network" in text_real
    assert "%0d" in text_real
    assert "species=9606" in text_real
    assert screening.results[0].name in text_real
    assert "offline" in text_real.lower()
    for pat in (
        re.compile(r"<script\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
        re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]?https?:", re.IGNORECASE),
        re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
    ):
        assert pat.search(text_real) is None

    # 2) With injected custom report_renderer -> exit code 0 and HTML created.
    out_html = tmp_path / "dossier.html"
    captured: list[dict[str, Any]] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            cli_mod,
            "_build_service",
            lambda **kw: PhenoCelService(
                registry=IndexRegistry(root=integration_indices_root, offline=True),
                report_renderer=make_stub_report_renderer(captured),
                offline=True,
            ),
        )
        res_ok = runner.invoke(
            cli_mod.app,
            [
                "export-report",
                "--input",
                str(in_json),
                "--output",
                str(out_html),
                "--title",
                "CLI Dossier",
                "--format",
                "json",
            ],
        )
    assert res_ok.exit_code == 0, res_ok.stderr
    exported = ExportReportResponse.model_validate_json(res_ok.stdout)
    assert Path(exported.output_path) == out_html
    assert out_html.is_file()
    assert len(captured) == 1

    # 3) Defensive exit code 2 ("S4B") branch when html_export cannot be imported.
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "phenocel.reports.html_export", None)
        res_s4b = runner.invoke(
            cli_mod.app,
            ["export-report", "--input", str(in_json), "--output", str(tmp_path / "s4b.html")],
        )
    assert res_s4b.exit_code == 2
    assert "S4B" in res_s4b.stderr


def test_cli_index_status_and_pull(
    integration_indices_root: Path,
    tmp_path: Path,
) -> None:
    """Verify ``phenocel index status`` and ``phenocel index pull`` (online/offline)."""
    res_status = runner.invoke(
        cli_mod.app,
        [
            "index",
            "status",
            "--index-root",
            str(integration_indices_root),
            "--verify-sha256",
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_status.exit_code == 0, res_status.stderr
    status_data = json.loads(res_status.stdout)
    assert status_data["index_version"] == "v0.1"
    assert all(c["local_complete"] and c["integrity_ok"] for c in status_data["contexts"])

    # Already-local pull succeeds offline with exit code 0.
    res_pull_ok = runner.invoke(
        cli_mod.app,
        [
            "index",
            "pull",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(integration_indices_root),
            "--offline",
            "--format",
            "json",
        ],
    )
    assert res_pull_ok.exit_code == 0, res_pull_ok.stderr
    pull_data = json.loads(res_pull_ok.stdout)
    assert pull_data["pulled"][0]["context_id"] == "tahoe_solid"

    # Missing index pull in offline mode fails with exit code 1.
    res_pull_missing = runner.invoke(
        cli_mod.app,
        [
            "index",
            "pull",
            "--context",
            "tahoe_solid",
            "--index-root",
            str(tmp_path / "empty_indices"),
            "--offline",
        ],
    )
    assert res_pull_missing.exit_code == 1
    assert "offline mode" in res_pull_missing.stderr.lower()
