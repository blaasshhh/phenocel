"""Unit tests for MCP v2 artifact store, path-traversal sandbox, resources, and plugin assets.

Runs cleanly WITHOUT optional ``fastmcp`` installed so CI always enforces MCP v2 security
invariants, Agent Plugins 1.0 manifest hygiene, and ``ground-truth.yaml`` biological cases.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phenocel.functional import load_bundled_collection, make_pathway_activity_hook
from phenocel.ids import get_default_id_bridge
from phenocel.io import LoadedDETable, NonFiniteAudit
from phenocel.mcp.artifacts import (
    DEFAULT_MAX_ARTIFACTS,
    ENV_REPORT_DIR,
    SessionArtifactStore,
    resolve_sandboxed_report_path,
)
from phenocel.mcp.resources import (
    DOCS_AGENT_RECIPES_MD,
    DOCS_TARA_GUARDRAILS_MD,
)
from phenocel.packs import (
    CellLineStatsLayer,
    PackBuilder,
    PackPerturbationInput,
    ViabilityRowInput,
)
from phenocel.schemas import (
    MRNA_VS_ENZYMATIC_NOTICE,
    ArtifactHandle,
    ExplainMatchResponseV2,
    IdMappingReport,
    MatchResultV2,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponseV2,
    SimulationSummaryResponse,
    ViabilityAssessment,
)
from phenocel.scoring import (
    SZALAI_PROLIF_DOWN,
    SZALAI_STRESS_UP,
    CoverageError,
    make_null_builder_hook,
    make_szalai_hook,
)
from phenocel.sdk import PhenoCel

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_provenance() -> ProvenanceBlockV2:
    return ProvenanceBlockV2(
        pack_id="test_pack",
        pack_version="0.1.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        cell_lines_scope=["A549"],
        scoring_method="masked_wxsum",
        indication_context="unspecified",
        air_gapped=True,
    )


def _make_match_result() -> MatchResultV2:
    return MatchResultV2(
        perturbation_id="CMPD_01",
        name="Sirolimus",
        modality="small_molecule",
        evidence_tier="experimental_direct",
        tau_score=91.5,
        raw_score=3.4,
        viability=ViabilityAssessment(
            viability_status="measured",
            experimental_source="emeraldbay_5d",
            viability_score=0.05,
            selectivity_index=0.1,
            severity="none",
            indication_context="unspecified",
            advisory_note="No cytotoxicity alert.",
        ),
        n_genes_measured=50,
    )


def _make_screening_response() -> ScreeningResponseV2:
    return ScreeningResponseV2(
        mode="mode_b_reversal",
        query_summary="Synthetic Mode B screen",
        results=[_make_match_result()],
        confidence=QueryConfidence(status="high", advisory_note="Strong signal."),
        n_genes_input=50,
        n_genes_measured=50,
        query_coverage=1.0,
        provenance=_make_provenance(),
    )


def _make_explanation_response() -> ExplainMatchResponseV2:
    return ExplainMatchResponseV2(
        mode="mode_b_reversal",
        query_label="Synthetic Mode B screen",
        candidate=_make_match_result(),
        confidence=QueryConfidence(status="high", advisory_note="Strong signal."),
        provenance=_make_provenance(),
    )


def _make_simulation_summary(artifact_id: str = "sim_0123456789ab") -> SimulationSummaryResponse:
    return SimulationSummaryResponse(
        artifact_handle=ArtifactHandle(
            artifact_id=artifact_id,
            kind="simulation",
            n_genes_measured=100,
            top_up=["CDKN1A"],
            top_down=["MYC"],
            expires_policy="session_lru_32",
            evidence_tier="virtual_cell_gpu",
        ),
        spec=PerturbationSpecV2(
            modality="small_molecule",
            pack_id="test_pack",
            drug_name="COMPOUND_001",
            smiles="CCO",
            concentration_um=0.5,
        ),
        confidence=QueryConfidence(status="moderate", advisory_note="OOD simulation."),
        viability=ViabilityAssessment(
            viability_status="not_measured",
            severity="none",
            indication_context="unspecified",
            advisory_note="Viability not measured for virtual-cell prediction.",
        ),
        cache_hits=0,
        cache_misses=1,
        provenance=_make_provenance().model_copy(
            update={"evidence_tier": "virtual_cell_gpu", "predictor_id": "cellgemma-e4b"}
        ),
    )


# ----------------------------------------------------------------------
# 1. SessionArtifactStore Tests
# ----------------------------------------------------------------------


def test_session_artifact_store_lru_eviction_and_validation() -> None:
    """Verify put/get, LRU recency touch, eviction policy, type checks, and capacity guards."""
    with pytest.raises(ValueError, match="max_entries"):
        SessionArtifactStore(max_entries=0)
    with pytest.raises(ValueError, match="max_entries"):
        SessionArtifactStore(max_entries=-5)
    with pytest.raises(ValueError, match="max_entries"):
        SessionArtifactStore(max_entries=True)

    default_store = SessionArtifactStore()
    assert default_store.max_entries == DEFAULT_MAX_ARTIFACTS
    assert default_store.expires_policy == f"session_lru_{DEFAULT_MAX_ARTIFACTS}"

    store = SessionArtifactStore(max_entries=2)
    assert store.expires_policy == "session_lru_2"

    scr_id = store.put_screening(_make_screening_response())
    exp_id = store.put_explanation(_make_explanation_response())
    assert scr_id.startswith("scr_") and len(scr_id) == 16
    assert exp_id.startswith("exp_") and len(exp_id) == 16
    assert len(store) == 2
    assert store.list_ids() == [scr_id, exp_id]

    # Touch scr_id so exp_id becomes least-recently-used.
    scr_entry = store.get(scr_id)
    assert scr_entry.kind == "screening"
    assert isinstance(scr_entry.payload, ScreeningResponseV2)
    assert scr_entry.payload.artifact_id == scr_id

    sim_id = store.put_simulation(_make_simulation_summary(), {"raw_lfc": [0.1, -0.2]})
    assert sim_id.startswith("sim_") and len(sim_id) == 16
    assert len(store) == 2
    assert store.list_ids() == [scr_id, sim_id]

    # Evicted exp_id raises actionable KeyError.
    with pytest.raises(KeyError, match="session_lru_2"):
        store.get(exp_id)

    # resolve_report_payload works on screening & simulation; resolve_explanation rejects non-exp.
    assert isinstance(store.resolve_report_payload(scr_id), ScreeningResponseV2)
    assert isinstance(store.resolve_report_payload(sim_id), SimulationSummaryResponse)
    with pytest.raises(ValueError, match="expected 'explanation'"):
        store.resolve_explanation(scr_id)

    exp2_id = store.put_explanation(_make_explanation_response())
    assert isinstance(store.resolve_explanation(exp2_id), ExplainMatchResponseV2)

    store.clear()
    assert len(store) == 0
    assert store.list_ids() == []


def test_session_artifact_store_thread_safety() -> None:
    """Concurrent multi-threaded put/get calls never corrupt OrderedDict or exceed capacity."""
    store = SessionArtifactStore(max_entries=16)
    errors: list[BaseException] = []

    def _worker(worker_idx: int) -> None:
        try:
            for step in range(40):
                aid = store.put_screening(_make_screening_response())
                with contextlib.suppress(KeyError):
                    # Allowed if evicted by another thread under max_entries=16.
                    _ = store.get(aid)
                assert len(store) <= 16
                _ = worker_idx + step
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(store) <= 16


# ----------------------------------------------------------------------
# 2. Hardened Path-Traversal Sandbox Tests (Ajuste #1)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "attack_slug",
    [
        "",
        "   ",
        " report.html",
        "report.html ",
        "../escape.html",
        "..\\escape.html",
        "../../etc/passwd.html",
        "/etc/passwd",
        "/tmp/evil.html",
        "C:\\Windows\\evil.html",
        "C:/Windows/evil.html",
        "report.html\x00.txt",
        "sub/report.html",
        "sub\\report.html",
        "..html",
        ".hidden.html",
        ".html",
        "NUL.html",
        "nul.html",
        "CON.foo.html",
        "PRN.html",
        "AUX.bar.html",
        "COM1.html",
        "COM9.report.html",
        "LPT1.html",
        "LPT9.x.html",
        "report.html:ads",
        "report.txt",
        "bad space.html",
        "a" * 81 + ".html",
    ],
)
def test_sandboxed_report_path_rejects_traversal_and_reserved_names(
    tmp_path: Path,
    attack_slug: str,
) -> None:
    """Every path-traversal, ADS, null-byte, length, and Windows device attack is rejected."""
    sandbox = tmp_path / "sandbox"
    outside_before = set(tmp_path.iterdir())

    with pytest.raises(ValueError):
        resolve_sandboxed_report_path(attack_slug, report_dir=sandbox)

    # Invalid slugs are rejected before creating or touching anything outside sandbox.
    assert set(tmp_path.iterdir()) == outside_before


def test_sandboxed_report_path_valid_env_directory_collision_and_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify valid slugs, PHENOCEL_REPORT_DIR env, directory collision, and symlink blocking."""
    sandbox = tmp_path / "reports_sandbox"
    monkeypatch.setenv(ENV_REPORT_DIR, str(sandbox))

    resolved = resolve_sandboxed_report_path("mtor_screen-v2.0.html")
    assert resolved.parent == sandbox.resolve()
    assert resolved.name == "mtor_screen-v2.0.html"

    # Non-str rejected cleanly.
    with pytest.raises(ValueError, match="must be a string"):
        resolve_sandboxed_report_path(123, report_dir=sandbox)  # type: ignore[arg-type]

    # Existing directory collision rejected.
    dir_target = sandbox / "dir_collision.html"
    dir_target.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="existing directory"):
        resolve_sandboxed_report_path("dir_collision.html", report_dir=sandbox)

    # Pre-planted symlink pointing outside sandbox must be rejected.
    outside_file = tmp_path / "escaped.html"
    symlink_path = sandbox / "evil_link.html"
    try:
        os.symlink(outside_file, symlink_path)
    except OSError:
        pytest.skip("OS environment does not allow unprivileged symlink creation")

    with pytest.raises(ValueError, match="symlink"):
        resolve_sandboxed_report_path("evil_link.html", report_dir=sandbox)
    assert not outside_file.exists()


# ----------------------------------------------------------------------
# 3. MCP v2 Resources & Agent Plugins 1.0 Manifest Hygiene
# ----------------------------------------------------------------------


def test_mcp_v2_resources_contain_verified_tara_legal_and_afk_facts() -> None:
    """Verify DOCS_TARA_GUARDRAILS_MD & DOCS_AGENT_RECIPES_MD carry exact v0.2 contracts."""
    for token in (
        "not_measured != 0.0",
        "EmeraldBay",
        "DepMap PRISM 24Q2",
        "academic_nc",
        "local_import_only",
        "Broad Portal Terms",
        "Abstain / Low Signal",
        "0.5183",
        "COMPOUND_001",
        "PASS_STRUCTURAL_GENUINE",
        "zero_shot_OOD",
        "wet_lab_equivalent=False",
        "PHENOCEL_REPORT_DIR",
    ):
        assert token in DOCS_TARA_GUARDRAILS_MD, f"Missing {token!r} in DOCS_TARA_GUARDRAILS_MD"

    for token in (
        "biomcp-python==0.7.3",
        "390",
        "372",
        "211,888",
        "CC BY-NC 4.0",
        "EGFR",
        "ABL1",
        "ALK",
        "KDR",
        "JAK1",
        "MET",
        "BTK",
        "SRC",
        "Biomni",
        "ToolUniverse",
    ):
        assert token in DOCS_AGENT_RECIPES_MD, f"Missing {token!r} in DOCS_AGENT_RECIPES_MD"


def test_agent_plugin_manifests_are_valid_and_free_of_local_paths() -> None:
    """Validate root plugin.json and .mcp.json structure and zero host-path leakage."""
    plugin_path = REPO_ROOT / "plugin.json"
    mcp_json_path = REPO_ROOT / ".mcp.json"
    assert plugin_path.is_file(), f"Missing {plugin_path}"
    assert mcp_json_path.is_file(), f"Missing {mcp_json_path}"

    home_name = Path.home().name
    forbidden_fragments = ("C:\\", "C:/", "/Users/", "/home/")

    plugin_raw = plugin_path.read_text(encoding="utf-8")
    mcp_raw = mcp_json_path.read_text(encoding="utf-8")
    for label, text in (("plugin.json", plugin_raw), (".mcp.json", mcp_raw)):
        assert "\r\n" not in text, f"CRLF detected in {label}"
        for frag in forbidden_fragments:
            assert frag not in text, f"Local path fragment {frag!r} leaked in {label}"
        if len(home_name) >= 3:
            assert home_name not in text, f"User home name leaked in {label}"

    plugin_data = json.loads(plugin_raw)
    assert plugin_data["schema_version"] == "1.0"
    assert plugin_data["name"] == "phenocel"
    assert "./skills/phenocel" in plugin_data["skills"]
    assert plugin_data["mcpServers"] == "./.mcp.json"

    mcp_data = json.loads(mcp_raw)
    assert "mcpServers" in mcp_data
    assert mcp_data["mcpServers"]["phenocel"]["command"] == "phenocel-mcp"
    assert mcp_data["mcpServers"]["phenocel"]["args"] == ["--transport", "stdio"]


# ----------------------------------------------------------------------
# 4. Executable ground-truth.yaml Verification (Ajuste #5)
# ----------------------------------------------------------------------


def _build_ground_truth_packs(pack_root: Path) -> dict[str, Any]:
    """Build compact commercial_safe + academic_nc Packs matching ground-truth.yaml cases."""
    rng = np.random.default_rng(202607)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchors = [
        "MTOR",
        "HDAC1",
        "ABL1",
        "EGFR",
        "GPNMB",
        "TP53",
        "CDKN1A",
        "MYC",
        "BCL2",
        "STAT3",
        *SZALAI_STRESS_UP,
        *SZALAI_PROLIF_DOWN,
    ]
    genes: list[str] = []
    seen: set[str] = set()
    for g in [*anchors, *pw_genes]:
        if g not in seen:
            seen.add(g)
            genes.append(g)
        if len(genes) >= 180:
            break

    g_len = len(genes)
    m = 36
    latent_u = rng.normal(0.0, 1.0, size=(m, 5))
    latent_v = rng.normal(0.0, 1.0, size=(5, g_len))
    de = (0.75 * (latent_u @ latent_v) + rng.normal(0.0, 0.25, size=(m, g_len))).astype(np.float32)

    mtor_up = list(range(25, 45))
    mtor_dn = list(range(45, 65))

    # Rows 0, 1, 2: Rapalogs sharing scaffold SC_RAPALOG
    for r in (0, 1, 2):
        de[r, mtor_up] = 4.3 + rng.normal(0.0, 0.1, size=len(mtor_up))
        de[r, mtor_dn] = -4.3 + rng.normal(0.0, 0.1, size=len(mtor_dn))
    # Row 3: Pan-cytotoxic Bortezomib matching MTOR strongly + high Szalai + high viability_score
    de[3, mtor_up] = 4.6
    de[3, mtor_dn] = -4.6
    for g in SZALAI_STRESS_UP:
        de[3, genes.index(g)] = 5.6
    for g in SZALAI_PROLIF_DOWN:
        de[3, genes.index(g)] = -5.2
    # Rows 4, 5: Inert sunscreens (Octinoxate, Avobenzone)
    for r in (4, 5):
        de[r, :] = rng.normal(0.0, 0.04, size=g_len).astype(np.float32)
        de[r, mtor_up] = -0.02
        de[r, mtor_dn] = 0.02

    # GPNMB inert across entire catalog (< delta_min=0.05)
    de[:, genes.index("GPNMB")] = rng.uniform(-0.008, 0.008, size=m).astype(np.float32)

    # Basal expression: EGFR measured at exact 0.0; TP53 Tara not_measured (NaN)
    basal_mean = np.full(g_len, 2.2, dtype=np.float32)
    basal_frac = np.full(g_len, 0.65, dtype=np.float32)
    basal_mask = np.ones(g_len, dtype=np.bool_)
    basal_mean[genes.index("EGFR")] = 0.0
    basal_frac[genes.index("EGFR")] = 0.0
    basal_mean[genes.index("TP53")] = np.nan
    basal_frac[genes.index("TP53")] = np.nan
    basal_mask[genes.index("TP53")] = False

    cell_lines = ("A549", "MCF7", "HT29", "HEPG2")
    pert_line_measured = np.ones((m, len(cell_lines)), dtype=np.bool_)
    pair_p: list[int] = []
    pair_l: list[int] = []
    pair_rows: list[np.ndarray] = []
    for p_idx in range(m):
        sigma = 0.15 * float(np.nanstd(de[p_idx]))
        for l_idx in range(len(cell_lines)):
            pair_p.append(p_idx)
            pair_l.append(l_idx)
            pair_rows.append((de[p_idx] + rng.normal(0.0, sigma, size=g_len)).astype(np.float16))
    cl_stats = CellLineStatsLayer(
        cell_lines=cell_lines,
        perturbation_line_measured=pert_line_measured,
        pair_perturbation_idx=np.asarray(pair_p, dtype=np.int32),
        pair_line_idx=np.asarray(pair_l, dtype=np.int32),
        pair_de=np.vstack(pair_rows),
        line_gene_indices=np.arange(g_len, dtype=np.int32),
    )

    perts: list[PackPerturbationInput] = []
    viab_rows: list[ViabilityRowInput] = []
    named_specs: list[tuple[str, str, str, str, tuple[str, ...], ViabilityRowInput]] = [
        (
            "sanity_sirolimus_5uM",
            "Sirolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.05, 0.2),
        ),
        (
            "sanity_everolimus_5uM",
            "Everolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.06, 0.18),
        ),
        (
            "sanity_temsirolimus_5uM",
            "Temsirolimus (5 uM)",
            "SC_RAPALOG",
            "MTOR inhibitor",
            ("MTOR",),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.07, 0.15),
        ),
        (
            "sanity_bortezomib_5uM",
            "Bortezomib (5 uM)",
            "SC_BORTEZ",
            "Proteasome inhibitor",
            ("PSMB5",),
            ViabilityRowInput("measured", "emeraldbay_5d", 1.55, 0.05),
        ),
        (
            "sanity_octinoxate_5uM",
            "Octinoxate (5 uM)",
            "SC_INERT_1",
            "Sunscreen",
            (),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.01, 0.01),
        ),
        (
            "sanity_avobenzone_5uM",
            "Avobenzone (5 uM)",
            "SC_INERT_2",
            "Sunscreen",
            (),
            ViabilityRowInput("measured", "emeraldbay_5d", 0.01, 0.01),
        ),
    ]
    for i in range(m):
        if i < len(named_specs):
            pid, name, scaf, moa, targets, vrow = named_specs[i]
            perts.append(
                PackPerturbationInput(
                    perturbation_id=pid,
                    name=name,
                    modality="small_molecule",
                    dose_um=5.0,
                    cell_line_scope="pan_line",
                    murcko_scaffold=scaf,
                    scaffold_cluster_id=scaf,
                    moa=moa,
                    clinical_phase="Approved",
                    known_targets=targets,
                    metadata_source="gt_synthetic",
                )
            )
            viab_rows.append(vrow)
        else:
            perts.append(
                PackPerturbationInput(
                    perturbation_id=f"gt_bg_{i:02d}_5uM",
                    name=f"Background-{i:02d}",
                    modality="small_molecule",
                    dose_um=5.0,
                    cell_line_scope="pan_line",
                    murcko_scaffold=f"SC_BG_{i:02d}",
                    scaffold_cluster_id=f"SC_BG_{i:02d}",
                    moa="background",
                    clinical_phase="Preclinical",
                    known_targets=(),
                    metadata_source="gt_synthetic",
                )
            )
            viab_rows.append(ViabilityRowInput("measured", "emeraldbay_5d", 0.05, 0.1))

    def _to_de_table(
        mat: np.ndarray,
        gene_list: list[str],
        pert_list: list[PackPerturbationInput],
    ) -> LoadedDETable:
        mask = np.isfinite(mat)
        n_nan = int(np.sum(~mask))
        return LoadedDETable(
            source_format="generic",
            perturbation_column="perturbation_id",
            perturbations=tuple(p.perturbation_id for p in pert_list),
            genes=tuple(gene_list),
            lfc_matrix=mat.astype(np.float32),
            stat_matrix=None,
            padj_matrix=None,
            measured_mask=mask,
            id_mapping_report=IdMappingReport(
                n_input=len(gene_list),
                n_resolved_exact=len(gene_list),
            ),
            nonfinite_audit=NonFiniteAudit(
                n_total_entries=int(mat.size),
                n_nan=n_nan,
                n_pos_inf=0,
                n_neg_inf=0,
                n_reclassified_to_not_measured=n_nan,
                affected_genes={},
            ),
            warnings=(),
        )

    builder = PackBuilder()
    builder.build_from_de_table(
        _to_de_table(de, genes, perts),
        pack_id="gt_commercial_pack",
        version="0.1.0",
        output_dir=pack_root / "gt_commercial_pack" / "0.1.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution="Synthetic ground-truth commercial fixture",
        perturbations=perts,
        cell_lines=cell_lines,
        doses_um=(5.0,),
        basal_mean=basal_mean,
        basal_expressed_frac=basal_frac,
        basal_measured_mask=basal_mask,
        cell_line_stats=cl_stats,
        viability_rows=viab_rows,
        szalai_hook=make_szalai_hook(),
        null_builder_hook=make_null_builder_hook(genes=genes),
        pathway_activity_hook=make_pathway_activity_hook(),
        overwrite=True,
    )
    builder.build_from_de_table(
        _to_de_table(de[:6, :30], genes[:30], perts[:6]),
        pack_id="gt_academic_nc_pack",
        version="0.1.0",
        output_dir=pack_root / "gt_academic_nc_pack" / "0.1.0",
        evidence_tier="experimental_direct",
        license_tier="academic_nc",
        upstream_license="CC-BY-NC-4.0",
        attribution="Synthetic ground-truth NC fixture",
        perturbations=perts[:6],
        cell_lines=("A549",),
        doses_um=(5.0,),
        overwrite=True,
    )
    return {
        "genes": genes,
        "mtor_lfc": {
            **{genes[idx]: 4.0 for idx in mtor_up},
            **{genes[idx]: -4.0 for idx in mtor_dn},
        },
    }


def test_ground_truth_yaml_all_eight_cases_execute(tmp_path: Path) -> None:
    """Parse skills/phenocel/sample/ground-truth.yaml and execute ALL 8 cases end-to-end."""
    yaml = pytest.importorskip("yaml")
    gt_path = REPO_ROOT / "skills" / "phenocel" / "sample" / "ground-truth.yaml"
    assert gt_path.is_file(), f"Missing {gt_path}"

    raw_text = gt_path.read_text(encoding="utf-8")
    assert "\r\n" not in raw_text, "ground-truth.yaml must use pure LF line endings"
    doc = yaml.safe_load(raw_text)
    cases_by_id = {c["id"]: c for c in doc["cases"]}

    expected_ids = {
        "tara_not_measured_vs_zero",
        "abstain_mode_c_gpnmb_inert",
        "abstain_mode_c_egfr_unexpressed",
        "abstain_null_noise_mode_b",
        "positive_control_mtor_phenocopy_scaffold_collapse",
        "indication_policy_oncology_vs_non_oncology",
        "alphafold_kinome_ser_thr_guardrail",
        "license_tier_academic_nc_gating",
    }
    assert set(cases_by_id.keys()) == expected_ids

    # Case 7: AlphaFold Kinome Ser/Thr guardrail against real bundled offline IdBridge.
    afk_case = cases_by_id["alphafold_kinome_ser_thr_guardrail"]
    bridge = get_default_id_bridge()
    for sym in afk_case["inputs"]["ser_thr_positive"]:
        eligible, msg = bridge.is_alphafold_kinome_ser_thr_eligible(sym)
        assert eligible is afk_case["expected"]["ser_thr_eligible"], f"{sym}: {msg}"
        assert afk_case["expected"]["external_license"] in msg
        assert len(bridge.map_to_uniprot(sym)) >= 1
    for sym in afk_case["inputs"]["tyrosine_excluded"]:
        eligible, msg = bridge.is_alphafold_kinome_ser_thr_eligible(sym)
        assert eligible is afk_case["expected"]["tyrosine_eligible"], f"{sym}: {msg}"
        assert "tyrosine" in msg.lower()

    # Build synthetic Pack v2 fixtures for SDK execution of cases 1-6 & 8.
    fx = _build_ground_truth_packs(tmp_path)
    with PhenoCel(pack_root=tmp_path, offline=True) as sdk:
        # Case 1: tara_not_measured_vs_zero
        c1 = cases_by_id["tara_not_measured_vs_zero"]
        r_tara = sdk.target(
            [c1["inputs"]["gene_measured_zero"], c1["inputs"]["gene_not_measured"]],
            pack="gt_commercial_pack",
            direction="down",
        )
        tbs_by_gene = {t.gene: t for t in r_tara.target_basal_summaries}
        assert tbs_by_gene["EGFR"].basal_status == c1["expected"]["egfr_basal_status"]
        assert tbs_by_gene["EGFR"].basal_mean_expr == c1["expected"]["egfr_basal_mean_expr"]
        assert tbs_by_gene["TP53"].basal_status == c1["expected"]["unmeasured_basal_status"]
        assert tbs_by_gene["TP53"].basal_mean_expr is c1["expected"]["unmeasured_basal_mean_expr"]
        with pytest.raises(CoverageError):
            sdk.reverse(
                lfc_map=fx["mtor_lfc"],
                pack="gt_commercial_pack",
                cell_lines=[c1["inputs"]["unknown_cell_line"]],
            )
        with pytest.raises(CoverageError):
            sdk.reverse(
                lfc_map=fx["mtor_lfc"],
                pack="gt_commercial_pack",
                dose_um=float(c1["inputs"]["unknown_dose_um"]),
            )

        # Case 2: abstain_mode_c_gpnmb_inert
        c2 = cases_by_id["abstain_mode_c_gpnmb_inert"]
        r_gpnmb = sdk.target(
            c2["inputs"]["target_genes"],
            pack="gt_commercial_pack",
            direction=c2["inputs"]["direction"],
        )
        assert r_gpnmb.confidence.status == c2["expected"]["confidence_status"]
        assert len(r_gpnmb.results) == c2["expected"]["results_count"]
        assert c2["expected"]["required_reason"] in r_gpnmb.confidence.reasons
        assert r_gpnmb.target_basal_summaries[0].low_dynamic_range_alert is True

        # Case 3: abstain_mode_c_egfr_unexpressed
        c3 = cases_by_id["abstain_mode_c_egfr_unexpressed"]
        r_egfr = sdk.target(
            c3["inputs"]["target_genes"],
            pack="gt_commercial_pack",
            direction=c3["inputs"]["direction"],
        )
        assert r_egfr.confidence.status == c3["expected"]["confidence_status"]
        assert len(r_egfr.results) == c3["expected"]["results_count"]
        assert c3["expected"]["required_reason"] in r_egfr.confidence.reasons
        assert r_egfr.target_basal_summaries[0].mrna_vs_enzymatic_notice == MRNA_VS_ENZYMATIC_NOTICE

        # Case 4: abstain_null_noise_mode_b
        c4 = cases_by_id["abstain_null_noise_mode_b"]
        noise_rng = np.random.default_rng(int(c4["inputs"]["seed"]))
        noise_genes = fx["genes"][80 : 80 + int(c4["inputs"]["n_genes"])]
        noise_lfc = {
            g: float(v)
            for g, v in zip(
                noise_genes,
                noise_rng.normal(0.0, 0.02, size=len(noise_genes)),
                strict=True,
            )
        }
        r_noise = sdk.reverse(lfc_map=noise_lfc, pack="gt_commercial_pack")
        assert r_noise.confidence.status == c4["expected"]["confidence_status"]
        assert len(r_noise.results) == c4["expected"]["results_count"]
        assert c4["expected"]["required_reason"] in r_noise.confidence.reasons

        # Case 5: positive_control_mtor_phenocopy_scaffold_collapse
        c5 = cases_by_id["positive_control_mtor_phenocopy_scaffold_collapse"]
        collapse_arg = c5["inputs"]["collapse_by"]
        r_mtor = sdk.reverse(
            lfc_map=fx["mtor_lfc"],
            pack="gt_commercial_pack",
            direction=c5["inputs"]["direction"],
            collapse_by=collapse_arg,
            indication=c5["inputs"]["indication_context"],
            top_k=int(c5["inputs"]["top_k"]),
        )
        assert r_mtor.confidence.status != c5["expected"]["confidence_status_not"]
        assert r_mtor.results
        assert r_mtor.results[0].scaffold_cluster_id == c5["expected"]["top1_scaffold_cluster_id"]
        assert r_mtor.results[0].cluster_size >= int(c5["expected"]["top1_cluster_size_min"])
        top5_ids = {r.perturbation_id for r in r_mtor.results[:5]}
        for forbidden_id in c5["expected"]["forbidden_in_top5"]:
            assert forbidden_id not in top5_ids

        # Case 6: indication_policy_oncology_vs_non_oncology
        c6 = cases_by_id["indication_policy_oncology_vs_non_oncology"]
        r_onc = sdk.reverse(
            lfc_map=fx["mtor_lfc"],
            pack="gt_commercial_pack",
            direction="mimic",
            indication="oncology",
            top_k=10,
        )
        r_non_onc = sdk.reverse(
            lfc_map=fx["mtor_lfc"],
            pack="gt_commercial_pack",
            direction="mimic",
            indication="non_oncology",
            top_k=10,
        )
        onc_ids = {r.perturbation_id for r in r_onc.results}
        non_onc_ids = {r.perturbation_id for r in r_non_onc.results}
        pan_id = c6["inputs"]["pan_cytotoxic_id"]
        assert (pan_id in onc_ids) is c6["expected"]["present_in_oncology"]
        assert (pan_id not in non_onc_ids) is c6["expected"]["excluded_in_non_oncology"]

        # Case 8: license_tier_academic_nc_gating
        c8 = cases_by_id["license_tier_academic_nc_gating"]
        packs_default = sdk.list_packs(allow_non_commercial=False, include_remote=False)
        packs_nc = sdk.list_packs(allow_non_commercial=True, include_remote=False)
        assert "gt_academic_nc_pack" not in {p.pack_id for p in packs_default.packs}
        assert "gt_academic_nc_pack" in {p.pack_id for p in packs_nc.packs}
        expected_viab_src = c8["expected"]["default_viability_source"]
        assert r_mtor.results[0].viability.experimental_source == expected_viab_src


def test_r2_block1_skill_cli_flags_and_collapse_by_scaffold_normalization() -> None:
    """Regression test (R2 BLOCK-1): SKILL.md CLI options exist, collapse_by='scaffold' works."""
    from typer.testing import CliRunner

    from phenocel.cli import _parse_collapse_by, app

    # 1) _parse_collapse_by accepts 'scaffold', normalizes alias 'murcko' -> 'scaffold'
    assert _parse_collapse_by("none") == "none"
    assert _parse_collapse_by("scaffold") == "scaffold"
    assert _parse_collapse_by("murcko") == "scaffold"
    assert _parse_collapse_by("moa") == "moa"

    # 2) DOCS_AGENT_RECIPES_MD uses valid collapse_by='scaffold' (never invalid 'murcko')
    assert 'collapse_by="scaffold"' in DOCS_AGENT_RECIPES_MD
    assert 'collapse_by="murcko"' not in DOCS_AGENT_RECIPES_MD

    # 3) SKILL.md CLI examples match real Typer CLI options (no broken --input/--gctx/--dose-um)
    skill_md = (REPO_ROOT / "skills" / "phenocel" / "SKILL.md").read_text(encoding="utf-8")
    assert "phenocel pack build my_deseq2.csv --pack-id" in skill_md
    assert "phenocel pack build --input" not in skill_md
    assert "phenocel pack import lincs --accession GSE92742" in skill_md
    assert "--gctx" not in skill_md
    assert "phenocel simulate --pack tahoe_100m_full" in skill_md
    assert "--concentration-um 0.5" in skill_md
    assert "phenocel export-report --input reverse_out.json --output report.html" in skill_md
    assert "phenocel export-report --artifact-id" not in skill_md

    runner = CliRunner()
    for subcmd, expected_tokens in (
        (["pack", "build", "--help"], ("--pack-id",)),
        (["pack", "import", "lincs", "--help"], ("--accession", "--matrix", "--gene-info")),
        (["simulate", "--help"], ("--pack", "--concentration-um", "--drug-name", "--smiles")),
        (["export-report", "--help"], ("--input", "--output")),
        (["reverse", "--help"], ("--collapse-by", "none|scaffold|moa")),
    ):
        res = runner.invoke(app, subcmd)
        assert res.exit_code == 0, f"{subcmd} failed: {res.output}"
        for tok in expected_tokens:
            assert tok in res.output, f"Missing {tok!r} in `phenocel {' '.join(subcmd)}`"


def test_r2_nit2_put_simulation_synchronizes_artifact_handle() -> None:
    """Regression test (R2 NIT-2): put_simulation syncs handle artifact_id & expires_policy."""
    from phenocel.schemas import (
        ArtifactHandle,
        PerturbationSpecV2,
        ProvenanceBlockV2,
        QueryConfidence,
        SimulationSummaryResponse,
        ViabilityAssessment,
    )

    store = SessionArtifactStore(max_entries=8)
    raw_summary = SimulationSummaryResponse(
        artifact_handle=ArtifactHandle(
            artifact_id="sim_placeholder",
            kind="simulation",
            n_genes_measured=10,
            top_up=["TP53"],
            top_down=["MYC"],
            expires_policy="stale_policy",
            evidence_tier="virtual_cell_gpu",
        ),
        spec=PerturbationSpecV2(
            modality="small_molecule",
            pack_id="tahoe_100m_full",
            drug_name="COMPOUND_001",
            smiles="CCO",
            concentration_um=0.5,
        ),
        confidence=QueryConfidence(status="moderate", reasons=[], advisory_note="ok"),
        viability=ViabilityAssessment(
            viability_status="not_measured",
            severity="not_measured",
            advisory_note="not measured",
        ),
        cache_hits=0,
        cache_misses=1,
        provenance=ProvenanceBlockV2(
            pack_id="tahoe_100m_full",
            pack_version="0.2.0",
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            predictor_id="cellgemma-e4b",
            domain_status="zero_shot_OOD",
            scoring_method="cellgemma",
        ),
    )
    aid = store.put_simulation(raw_summary, artifact=object())
    stored = store.get(aid)
    assert isinstance(stored.payload, SimulationSummaryResponse)
    assert stored.payload.artifact_handle.artifact_id == aid
    assert stored.payload.artifact_handle.expires_policy == "session_lru_8"
