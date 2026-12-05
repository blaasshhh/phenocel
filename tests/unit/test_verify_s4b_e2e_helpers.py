"""Offline unit tests for pure helper functions in ``scripts/verify_s4b_mcp_e2e.py``."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

from phenocel.reports import render_html_report
from phenocel.schemas import (
    RESEARCH_USE_ONLY_NOTICE,
    CandidateDiagnostic,
    MatchResult,
    ProvenanceBlock,
    ScreeningResponse,
    SearchDiagnosticsModel,
    TargetBasalSummary,
    ToxicityAlert,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_s4b_mcp_e2e.py"


def _load_e2e_module() -> ModuleType:
    mod_name = "verify_s4b_mcp_e2e"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


e2e_mod = _load_e2e_module()


def _make_provenance(context_id: str = "k562_aligned") -> ProvenanceBlock:
    return ProvenanceBlock(
        model_id="google/cellgemma-e4b",
        model_revision="v0.1-test",
        context_id=context_id,  # type: ignore[arg-type]
        decoder_name="tahoe",
        backend_type="null",
        quantization="bf16",
        precision_warning=None,
        domain_status="in_distribution",
        index_version="v0.1",
        concentration_um=0.5,
        n_repeats=5,
        cache_hit=False,
        timestamp_utc=datetime(2026, 4, 15, 12, 0, 0, tzinfo=UTC),
    )


def _make_populated_screening() -> ScreeningResponse:
    prov = _make_provenance("k562_aligned")
    tox = ToxicityAlert(
        viability_stress_score=0.4,
        severity="none",
        is_pan_toxic_confounder=False,
        stress_genes_triggered=[],
        advisory_note="No elevated viability/stress confounder detected (Z=0.40).",
    )
    match = MatchResult(
        perturbation_id="drug_sirolimus",
        name="sirolimus",
        modality="small_molecule",
        context_id="k562_aligned",
        concentration_um=0.5,
        moa="mTOR inhibitor",
        clinical_phase="Launched",
        known_targets=["MTOR"],
        tau_score=98.2,
        stage1_xsum=2.34,
        promiscuity_score=0.05,
        viability_stress_score=0.4,
        toxicity_alert=tox,
        matched_genes_up=["MTOR", "RPTOR"],
        matched_genes_down=["EIF4EBP1", "RPS6KB1"],
        provenance=prov,
    )
    diag = CandidateDiagnostic(
        perturbation_id="drug_sirolimus",
        promiscuity_alert=False,
        smiles_canonical="CO",
        inchikey="QFJCFFKZVLNLDQ-UHFFFAOYSA-N",
    )
    return ScreeningResponse(
        mode="mode_a_phenocopy",
        query_summary="MTOR CRISPRi phenocopy in k562_aligned",
        results=[match],
        candidate_diagnostics=[diag],
        diagnostics=SearchDiagnosticsModel(
            context_id="k562_aligned",
            index_version="v0.1",
            mode="search",
            query_origin="catalog_indexed",
            direction="mimic",
            rank_metric="stage1_xsum",
            top_n=50,
            tau_calibration_method="null_quantiles_all_vs_all",
            strict_sign=True,
            exclude_high_toxicity=False,
            n_candidates_total=100,
            n_candidates_eligible=80,
            n_returned=1,
            n_query_genes_input=4,
            n_query_genes_matched=4,
            query_coverage=1.0,
            n_up_selected=2,
            n_down_selected=2,
            undersized_signature=False,
            background_policy="all_small_molecule_v0.1",
            background_n=80,
        ),
        warnings=[],
        provenance=prov,
    )


def _make_empty_softclamp_screening() -> ScreeningResponse:
    prov = _make_provenance("tahoe_solid")
    return ScreeningResponse(
        mode="mode_c_target_modulation",
        query_summary="GPNMB down modulation in tahoe_solid",
        results=[],
        candidate_diagnostics=[],
        target_basal_summaries=[
            TargetBasalSummary(
                gene="GPNMB",
                desired_direction="down",
                basal_mean_expr=0.002,
                basal_expressed_frac=0.01,
                basal_expr_source="controls_sample",
                n_catalog_rows_checked=100,
                lfc_min=0.0,
                lfc_median=0.0,
                lfc_max=1.85,
                n_positive_lfc_rows=42,
                n_negative_lfc_rows=0,
                warning="GPNMB is near basal zero; soft-clamp produces 0 negative LFC rows.",
            )
        ],
        diagnostics=SearchDiagnosticsModel(
            context_id="tahoe_solid",
            index_version="v0.1",
            mode="target_modulators",
            query_origin="target_modulation",
            direction=None,
            rank_metric="target_specificity",
            top_n=None,
            tau_calibration_method="same_decoder_catalog_percentile",
            strict_sign=True,
            exclude_high_toxicity=False,
            n_candidates_total=100,
            n_candidates_eligible=0,
            n_returned=0,
            n_query_genes_input=1,
            n_query_genes_matched=1,
            query_coverage=1.0,
            n_up_selected=0,
            n_down_selected=1,
            undersized_signature=False,
            background_policy="same_decoder_tahoe",
            background_n=100,
        ),
        warnings=["Soft-clamp basal-zero guard: 0 negative LFC rows available for GPNMB down."],
        provenance=prov,
    )


def test_portable_path_str_conversions(tmp_path: Path) -> None:
    """Verify repo-relative POSIX, home-relative ``~/...``, and ``None`` handling."""
    fake_home = tmp_path / "home_dir"
    fake_repo = fake_home / "projects" / "phenocel"
    nested_file = fake_repo / "benchmarks" / "s4b_mcp_biomcp_e2e.json"
    home_file = fake_home / ".cache" / "report.html"

    assert e2e_mod._portable_path_str(None) is None
    assert (
        e2e_mod._portable_path_str(nested_file, cwd=fake_repo, home=fake_home)
        == "benchmarks/s4b_mcp_biomcp_e2e.json"
    )
    assert (
        e2e_mod._portable_path_str(home_file, cwd=fake_repo, home=fake_home)
        == "~/.cache/report.html"
    )
    assert e2e_mod._portable_path_str(fake_home, cwd=fake_repo, home=fake_home) == "~"


def test_audit_html_report_passes_real_populated_and_softclamp_reports(tmp_path: Path) -> None:
    """Real HTML from ``render_html_report`` passes audit for populated and empty soft-clamp."""
    pop_html = tmp_path / "populated.html"
    render_html_report(
        _make_populated_screening(),
        pop_html,
        title="Populated MTOR Report",
    )
    pop_audit = e2e_mod.audit_html_report(
        pop_html,
        require_stringdb=True,
        expected_substrings=("Populated MTOR Report", "sirolimus", "MTOR"),
    )
    assert pop_audit["passed"] is True, pop_audit["failures"]
    assert pop_audit["crlf_count"] == 0
    assert pop_audit["size_bytes"] > 0
    assert pop_audit["stringdb_link_count"] >= 1
    assert pop_audit["stringdb_multigene_link_count"] >= 1
    assert pop_audit["svg_count"] >= 1
    assert pop_audit["failures"] == []

    empty_html = tmp_path / "softclamp.html"
    render_html_report(
        _make_empty_softclamp_screening(),
        empty_html,
        title="GPNMB Down Soft-Clamp Report",
    )
    empty_audit = e2e_mod.audit_html_report(
        empty_html,
        require_stringdb=False,
        expected_substrings=("GPNMB Down Soft-Clamp Report", "GPNMB"),
    )
    assert empty_audit["passed"] is True, empty_audit["failures"]
    assert empty_audit["crlf_count"] == 0
    assert empty_audit["failures"] == []


def test_audit_html_report_detects_all_failure_modes(tmp_path: Path) -> None:
    """Reject CRLF, external assets, CSS @import/url, missing RUO/provenance, innerHTML, STRING."""
    base_html = tmp_path / "base.html"
    render_html_report(_make_populated_screening(), base_html, title="Base Report")
    clean_text = base_html.read_text(encoding="utf-8")

    # Missing file
    missing = e2e_mod.audit_html_report(tmp_path / "does_not_exist.html")
    assert missing["passed"] is False
    assert any("does not exist" in f for f in missing["failures"])

    # CRLF line endings
    crlf_file = tmp_path / "crlf.html"
    crlf_file.write_bytes(clean_text.replace("\n", "\r\n").encode("utf-8"))
    res_crlf = e2e_mod.audit_html_report(crlf_file)
    assert res_crlf["passed"] is False
    assert res_crlf["crlf_count"] > 0
    assert any("CRLF" in f for f in res_crlf["failures"])

    cases: list[tuple[str, str, str]] = [
        (
            "ext_script",
            clean_text.replace(
                "</body>",
                '<script src="https://cdn.example.com/x.js"></script></body>',
            ),
            "script src",
        ),
        (
            "ext_link",
            clean_text.replace(
                "</head>",
                '<link rel="stylesheet" href="https://cdn.example.com/a.css"></head>',
            ),
            "link href",
        ),
        (
            "ext_img",
            clean_text.replace("</body>", '<img src="https://cdn.example.com/logo.png"></body>'),
            "img src",
        ),
        (
            "css_import",
            clean_text.replace(
                "</style>",
                "@import url(https://fonts.example.com/font.css);\n</style>",
                1,
            ),
            "@import",
        ),
        (
            "css_url",
            clean_text.replace(
                "</style>",
                ".x { background-image: url(https://cdn.example.com/bg.png); }\n</style>",
                1,
            ),
            "url()",
        ),
        (
            "missing_ruo",
            clean_text.replace(RESEARCH_USE_ONLY_NOTICE, "REDACTED"),
            "RESEARCH_USE_ONLY_NOTICE",
        ),
        (
            "missing_provenance",
            clean_text.replace("google/cellgemma-e4b", "unknown-model"),
            "google/cellgemma-e4b",
        ),
        (
            "inner_html",
            clean_text.replace("</body>", "<script>el.innerHTML = '<b>x</b>';</script></body>"),
            "innerHTML",
        ),
        (
            "missing_stringdb",
            clean_text.replace(
                "https://string-db.org/cgi/network?identifiers=",
                "https://example.invalid/?q=",
            ),
            "STRING-db",
        ),
    ]
    for name, mutated, expected_hint in cases:
        mut_path = tmp_path / f"{name}.html"
        mut_path.write_bytes(mutated.encode("utf-8"))
        audit = e2e_mod.audit_html_report(mut_path, require_stringdb=True)
        assert audit["passed"] is False, f"Case {name} unexpectedly passed"
        assert any(expected_hint in f for f in audit["failures"]), (
            f"Case {name} missing hint {expected_hint!r} in {audit['failures']}"
        )


def test_validate_and_write_e2e_json_payload(tmp_path: Path) -> None:
    """Accept clean URLs/timestamps; reject NaN/Inf and local Windows/POSIX path leaks."""
    clean_payload = {
        "generated_utc": "2026-12-04T20:48:39+00:00",
        "urls": [
            "https://string-db.org/cgi/network?identifiers=MTOR%0dRPTOR&species=9606",
            "https://example.org/home/docs",
            "http://127.0.0.1:8765/mcp",
            "phenocel://indices/catalog",
            "phenocel://contexts/k562_aligned/metadata",
            "biomcp://instructions.md",
        ],
        "portable_paths": [
            "benchmarks/s4b_mcp_biomcp_e2e.json",
            ".cache/s4b/reports/mode_a_mtor_stdio.html",
            "~/.cache/phenocel/indices",
        ],
        "score": 99.5,
    }
    assert e2e_mod.validate_e2e_json_payload(clean_payload) == []

    out_json = tmp_path / "sub" / "clean.json"
    written = e2e_mod.write_e2e_json(clean_payload, out_json)
    assert written == out_json
    raw = out_json.read_bytes()
    assert b"\r\n" not in raw
    assert raw.endswith(b"\n")

    # Non-finite floats rejected
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        bad_payload = {"metric": bad_num}
        violations = e2e_mod.validate_e2e_json_payload(bad_payload)
        assert violations, f"Expected violation for {bad_num!r}"
        with pytest.raises(ValueError, match="validation failed"):
            e2e_mod.write_e2e_json(bad_payload, tmp_path / "bad_num.json")

    # Absolute local filesystem paths rejected
    bad_paths = [
        r"C:\Users\alice\file.html",
        "C:/Users/alice/file.html",
        r"D:\repo\foo.json",
        "/Users/alice/foo.json",
        "/home/alice/foo.json",
    ]
    for leak in bad_paths:
        bad_payload = {"nested": [{"path": leak}]}
        violations = e2e_mod.validate_e2e_json_payload(bad_payload)
        assert violations, f"Expected path-leak violation for {leak!r}"
        with pytest.raises(ValueError, match="validation failed"):
            e2e_mod.write_e2e_json(bad_payload, tmp_path / "bad_path.json")
