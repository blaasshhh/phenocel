"""End-to-end integration tests for the hardened PhenoCel MCP v2 server (7 tools + 4 resources)."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx

fastmcp = pytest.importorskip("fastmcp")

from phenocel.enrichment import (  # noqa: E402
    ENRICHR_ADD_LIST_URL,
    ENRICHR_ENRICH_URL,
    EUROPE_PMC_SEARCH_URL,
    THIRD_PARTY_PRIVACY_NOTICE,
    EnrichmentCache,
    EnrichmentClient,
)
from phenocel.functional import (  # noqa: E402
    load_bundled_collection,
    make_pathway_activity_hook,
)
from phenocel.io import LoadedDETable, NonFiniteAudit  # noqa: E402
from phenocel.mcp.artifacts import SessionArtifactStore  # noqa: E402
from phenocel.mcp.resources import (  # noqa: E402
    DOCS_AGENT_RECIPES_URI,
    DOCS_TARA_GUARDRAILS_URI,
    PACK_METADATA_URI_TEMPLATE,
    PACKS_CATALOG_URI,
)
from phenocel.mcp.server_v2 import create_mcp_server_v2  # noqa: E402
from phenocel.packs import (  # noqa: E402
    CellLineStatsLayer,
    PackBuilder,
    PackPerturbationInput,
    ViabilityRowInput,
)
from phenocel.predictors import PredictionArtifact, PredictionRequest  # noqa: E402
from phenocel.schemas import (  # noqa: E402
    RESEARCH_USE_ONLY_NOTICE_V2,
    ExplainMatchResponseV2,
    ExportReportResponseV2,
    IdMappingReport,
    PackListResponse,
    PerturbationSpecV2,
    ProvenanceBlockV2,
    QueryConfidence,
    ScreeningResponseV2,
    SimulationSummaryResponse,
    ViabilityAssessment,
)
from phenocel.scoring import (  # noqa: E402
    SZALAI_PROLIF_DOWN,
    SZALAI_STRESS_UP,
    PackScorerV2,
    make_null_builder_hook,
    make_szalai_hook,
)
from phenocel.sdk import PhenoCel  # noqa: E402

EXPECTED_V2_TOOLS = {
    "list_packs",
    "search_phenocopies",
    "reverse_disease_signature",
    "find_target_modulators",
    "explain_match",
    "simulate_perturbation",
    "export_report",
}

EXPECTED_V2_STATIC_RESOURCES = {
    PACKS_CATALOG_URI,
    DOCS_TARA_GUARDRAILS_URI,
    DOCS_AGENT_RECIPES_URI,
}


def _build_mcp_v2_pack_fixture(pack_root: Path) -> dict[str, Any]:
    """Build compact commercial_safe + academic_nc Packs for MCP v2 integration testing."""
    rng = np.random.default_rng(2026071)
    col = load_bundled_collection("compact_primary")
    pw_genes = sorted({g for gmap in col.pathway_genes.values() for g in gmap})

    anchors = [
        "MTOR",
        "EGFR",
        "CD274",
        "GPNMB",
        "TP53",
        "ABL1",
        "HDAC1",
        "MYC",
        "CDKN1A",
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
        if len(genes) >= 160:
            break

    g_len = len(genes)
    m = 30
    latent_u = rng.normal(0.0, 1.0, size=(m, 5))
    latent_v = rng.normal(0.0, 1.0, size=(5, g_len))
    de = (0.7 * (latent_u @ latent_v) + rng.normal(0.0, 0.25, size=(m, g_len))).astype(np.float32)

    sig_up_idx = list(range(20, 40))
    sig_dn_idx = list(range(40, 60))
    sig_up_genes = [genes[i] for i in sig_up_idx]
    sig_dn_genes = [genes[i] for i in sig_dn_idx]

    # Row 0: Sirolimus (Ser/Thr kinase MTOR target) — strong reverser & CD274 down modulator
    de[3:, genes.index("CD274")] = rng.uniform(-0.25, 0.25, size=m - 3).astype(np.float32)
    de[0, sig_up_idx] = -4.2 + rng.normal(0.0, 0.1, size=len(sig_up_idx))
    de[0, sig_dn_idx] = 4.2 + rng.normal(0.0, 0.1, size=len(sig_dn_idx))
    de[0, genes.index("CD274")] = -8.5
    # Row 1: Erlotinib (Tyrosine kinase EGFR target) — second strong hit for AFK Tyr check
    de[1, sig_up_idx] = -3.7 + rng.normal(0.0, 0.1, size=len(sig_up_idx))
    de[1, sig_dn_idx] = 3.7 + rng.normal(0.0, 0.1, size=len(sig_dn_idx))
    de[1, genes.index("CD274")] = -2.1
    # Row 2: CRISPRi MTOR query matching Sirolimus/Erlotinib for Mode A
    de[2, sig_up_idx] = -4.0 + rng.normal(0.0, 0.1, size=len(sig_up_idx))
    de[2, sig_dn_idx] = 4.0 + rng.normal(0.0, 0.1, size=len(sig_dn_idx))
    de[2, genes.index("MTOR")] = -3.2

    # GPNMB inert across entire catalog (< delta_min=0.05)
    de[:, genes.index("GPNMB")] = rng.uniform(-0.008, 0.008, size=m).astype(np.float32)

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
    for i in range(m):
        if i == 0:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="cmpd_sirolimus",
                    name="Sirolimus",
                    modality="small_molecule",
                    dose_um=5.0,
                    cell_line_scope="pan_line",
                    smiles_canonical="CC1CCC2CC(/C=C/C=C/C=C/C(CC(C(=O)C(C(C(=O)CC(C(=O)C)C)O)C)O)C)OC(=O)C1",
                    inchikey="QFJCFFKZVLNPSU-NXLGMZPFSA-N",
                    murcko_scaffold="SC_RAPA",
                    scaffold_cluster_id="SC_RAPA",
                    moa="mTOR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("MTOR",),
                    metadata_source="mcp_v2_test",
                )
            )
            viab_rows.append(ViabilityRowInput("measured", "emeraldbay_5d", 0.05, 0.2))
        elif i == 1:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="cmpd_erlotinib",
                    name="Erlotinib",
                    modality="small_molecule",
                    dose_um=5.0,
                    cell_line_scope="pan_line",
                    smiles_canonical="COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
                    inchikey="AAKJLRODVIANHI-UHFFFAOYSA-N",
                    murcko_scaffold="SC_QUINAZ",
                    scaffold_cluster_id="SC_QUINAZ",
                    moa="EGFR inhibitor",
                    clinical_phase="Approved",
                    known_targets=("EGFR",),
                    metadata_source="mcp_v2_test",
                )
            )
            viab_rows.append(ViabilityRowInput("measured", "emeraldbay_5d", 0.08, 0.15))
        elif i == 2:
            perts.append(
                PackPerturbationInput(
                    perturbation_id="crispr_MTOR",
                    name="MTOR",
                    modality="crispr_knockdown",
                    dose_um=None,
                    cell_line_scope="pan_line",
                    moa="CRISPR knockdown",
                    known_targets=("MTOR",),
                    metadata_source="mcp_v2_test",
                )
            )
            viab_rows.append(ViabilityRowInput("not_measured", None, None, None))
        else:
            perts.append(
                PackPerturbationInput(
                    perturbation_id=f"cmpd_bg_{i:02d}",
                    name=f"Background-{i:02d}",
                    modality="small_molecule",
                    dose_um=5.0,
                    cell_line_scope="pan_line",
                    murcko_scaffold=f"SC_BG_{i:02d}",
                    scaffold_cluster_id=f"SC_BG_{i:02d}",
                    moa="background",
                    clinical_phase="Preclinical",
                    known_targets=(),
                    metadata_source="mcp_v2_test",
                )
            )
            viab_rows.append(ViabilityRowInput("measured", "emeraldbay_5d", 0.04, 0.1))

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
        pack_id="mcp_v2_comm",
        version="0.1.0",
        output_dir=pack_root / "mcp_v2_comm" / "0.1.0",
        evidence_tier="experimental_direct",
        license_tier="commercial_safe",
        upstream_license="CC-BY-4.0",
        attribution="MCP v2 commercial test pack",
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
        pack_id="mcp_v2_nc",
        version="0.1.0",
        output_dir=pack_root / "mcp_v2_nc" / "0.1.0",
        evidence_tier="experimental_direct",
        license_tier="academic_nc",
        upstream_license="CC-BY-NC-4.0",
        attribution="MCP v2 academic NC test pack",
        perturbations=perts[:6],
        cell_lines=("A549",),
        doses_um=(5.0,),
        overwrite=True,
    )
    return {
        "genes": genes,
        "sig_up_genes": sig_up_genes,
        "sig_dn_genes": sig_dn_genes,
        "sig_lfc": {
            **{g: 4.0 for g in sig_up_genes},
            **{g: -4.0 for g in sig_dn_genes},
        },
    }


@pytest.fixture
def mcp_v2_env(tmp_path: Path) -> dict[str, Any]:
    pack_root = tmp_path / "packs"
    report_dir = tmp_path / "reports_sandbox"
    fx = _build_mcp_v2_pack_fixture(pack_root)
    return {
        "tmp_path": tmp_path,
        "pack_root": pack_root,
        "report_dir": report_dir,
        **fx,
    }


class _Mock19KPredictor:
    """Mock Layer 3 predictor returning full 19,720-gene or Stage-1-only Tara artifacts."""

    def __init__(
        self,
        *,
        anchor_genes: list[str],
        up_genes: list[str],
        down_genes: list[str],
        stage1_only: bool = False,
    ) -> None:
        self._anchor_genes = list(anchor_genes)
        self._up_genes = list(up_genes)
        self._down_genes = list(down_genes)
        self._stage1_only = stage1_only

    @property
    def predictor_id(self) -> str:
        return "mock-cellgemma"

    @property
    def evidence_tier(self) -> Any:
        return "virtual_cell_gpu"

    @property
    def license_tier(self) -> Any:
        return "commercial_safe"

    @property
    def upstream_license(self) -> str:
        return "Apache-2.0"

    async def predict(self, request: PredictionRequest) -> PredictionArtifact:
        n_total = 19_720
        genes = list(self._anchor_genes)
        seen = set(genes)
        idx = 0
        while len(genes) < n_total:
            cand = f"SYNTHGENE_{idx:05d}"
            idx += 1
            if cand not in seen:
                seen.add(cand)
                genes.append(cand)

        prov = ProvenanceBlockV2(
            pack_id=request.spec.pack_id,
            pack_version="0.1.0",
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            cell_lines_scope=["A549"],
            predictor_id="mock-cellgemma",
            quantization="nf4",
            precision_warning="Simulated in nf4 quantization.",
            domain_status=request.domain_status,
            scoring_method="cellgemma_forward",
            indication_context=request.indication_context,
            air_gapped=True,
        )
        viab = ViabilityAssessment(
            viability_status="not_measured",
            severity="none",
            indication_context=request.indication_context,
            advisory_note="Viability not measured for virtual-cell prediction.",
        )
        conf = QueryConfidence(status="moderate", advisory_note="Virtual-cell OOD prediction.")

        if self._stage1_only:
            return PredictionArtifact(
                predictor_id="mock-cellgemma",
                spec=request.spec,
                evidence_tier="virtual_cell_gpu",
                license_tier="commercial_safe",
                upstream_license="Apache-2.0",
                domain_status=request.domain_status,
                stage2_status="not_measured",
                genes=tuple(genes),
                predicted_lfc=None,
                measured_mask=np.zeros(n_total, dtype=np.bool_),
                viability=viab,
                confidence=conf,
                provenance=prov,
                stage1_up=tuple(self._down_genes[:15]),
                stage1_down=tuple(self._up_genes[:15]),
                cache_hits=0,
                cache_misses=1,
            )

        lfc = np.zeros(n_total, dtype=np.float32)
        gene_pos = {g: i for i, g in enumerate(genes)}
        for g in self._up_genes:
            lfc[gene_pos[g]] = -4.1
        for g in self._down_genes:
            lfc[gene_pos[g]] = 4.1
        return PredictionArtifact(
            predictor_id="mock-cellgemma",
            spec=request.spec,
            evidence_tier="virtual_cell_gpu",
            license_tier="commercial_safe",
            upstream_license="Apache-2.0",
            domain_status=request.domain_status,
            stage2_status="measured",
            genes=tuple(genes),
            predicted_lfc=lfc,
            measured_mask=np.ones(n_total, dtype=np.bool_),
            viability=viab,
            confidence=conf,
            provenance=prov,
            stage1_up=tuple(self._down_genes[:15]),
            stage1_down=tuple(self._up_genes[:15]),
            cache_hits=0,
            cache_misses=1,
        )

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_mcp_v2_tools_resources_privacy_and_nc_gating(mcp_v2_env: dict[str, Any]) -> None:
    """Verify exact 7 tools, 3 static resources, 1 template, zero host paths, and NC gating."""
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(sdk, report_dir=mcp_v2_env["report_dir"])
        async with fastmcp.Client(server) as client:
            tools = await client.list_tools()
            assert {t.name for t in tools} == EXPECTED_V2_TOOLS
            assert all(t.output_schema is not None for t in tools)

            resources = await client.list_resources()
            res_by_uri = {str(r.uri): r for r in resources}
            assert set(res_by_uri.keys()) == EXPECTED_V2_STATIC_RESOURCES
            assert res_by_uri[PACKS_CATALOG_URI].mime_type == "application/json"
            assert res_by_uri[DOCS_TARA_GUARDRAILS_URI].mime_type == "text/markdown"
            assert res_by_uri[DOCS_AGENT_RECIPES_URI].mime_type == "text/markdown"

            templates = await client.list_resource_templates()
            assert len(templates) == 1
            assert templates[0].uri_template == PACK_METADATA_URI_TEMPLATE

            # Privacy check on catalog and pack metadata resources (Ajuste #4).
            cat_text = (await client.read_resource(PACKS_CATALOG_URI))[0].text
            meta_text = (await client.read_resource("phenocel://packs/mcp_v2_comm/metadata"))[
                0
            ].text
            home_name = Path.home().name
            for label, payload_txt in (("catalog", cat_text), ("metadata", meta_text)):
                assert str(mcp_v2_env["tmp_path"]) not in payload_txt, f"tmp_path leaked in {label}"
                if len(home_name) >= 3:
                    assert home_name not in payload_txt, f"home name leaked in {label}"

            meta_obj = json.loads(meta_text)
            assert "pack_dir" not in meta_obj
            assert meta_obj["pack_id"] == "mcp_v2_comm"
            assert meta_obj["gene_vocab_omitted_for_context_budget"] is True
            assert len(meta_obj["gene_vocab_sample"]) == 10
            assert meta_obj["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE_V2

            # academic_nc pack metadata MUST NOT leak when allow_non_commercial=False.
            with pytest.raises(Exception, match="academic_nc|non-commercial|not allowed|license"):
                await client.read_resource("phenocel://packs/mcp_v2_nc/metadata")

            # list_packs NC gating.
            res_comm = await client.call_tool(
                "list_packs",
                {"allow_non_commercial": False, "include_remote": False},
            )
            assert not res_comm.is_error
            parsed_comm = PackListResponse.model_validate(res_comm.structured_content)
            assert "mcp_v2_comm" in {p.pack_id for p in parsed_comm.packs}
            assert "mcp_v2_nc" not in {p.pack_id for p in parsed_comm.packs}

            res_nc = await client.call_tool(
                "list_packs",
                {"allow_non_commercial": True, "include_remote": False},
            )
            assert not res_nc.is_error
            parsed_nc = PackListResponse.model_validate(res_nc.structured_content)
            assert "mcp_v2_nc" in {p.pack_id for p in parsed_nc.packs}

            # Zero silent substitution on missing pack, missing cell line, missing dose.
            for args in (
                {"pack_id": "nonexistent_pack", "lfc_map": mcp_v2_env["sig_lfc"]},
                {
                    "pack_id": "mcp_v2_comm",
                    "lfc_map": mcp_v2_env["sig_lfc"],
                    "cell_lines": ["MISSING_LINE"],
                },
                {
                    "pack_id": "mcp_v2_comm",
                    "lfc_map": mcp_v2_env["sig_lfc"],
                    "dose_um": 999.0,
                },
            ):
                err = await client.call_tool(
                    "reverse_disease_signature",
                    args,
                    raise_on_error=False,
                )
                assert err.is_error


@pytest.mark.asyncio
async def test_mcp_v2_modes_abc_root_provenance_bounds_and_afk_handoff(
    mcp_v2_env: dict[str, Any],
) -> None:
    """Verify Modes A/B/C, root-only provenance, upper bounds (<=100), and UniProt/AFK fields."""
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(sdk, report_dir=mcp_v2_env["report_dir"])
        async with fastmcp.Client(server) as client:
            # Mode A
            res_a = await client.call_tool(
                "search_phenocopies",
                {
                    "pack_id": "mcp_v2_comm",
                    "gene_symbol": "MTOR",
                    "modalities": ["small_molecule"],
                    "top_k": 5,
                },
            )
            assert not res_a.is_error
            raw_a = res_a.structured_content
            assert "provenance" in raw_a
            assert all("provenance" not in item for item in raw_a["results"])
            parsed_a = ScreeningResponseV2.model_validate(raw_a)
            assert parsed_a.artifact_id and parsed_a.artifact_id.startswith("scr_")
            assert parsed_a.results

            # Composable BioMCP + AlphaFold Kinome handoff metadata on Ser/Thr vs Tyr hits.
            by_id = {r.perturbation_id: r for r in parsed_a.results}
            assert "cmpd_sirolimus" in by_id and "cmpd_erlotinib" in by_id
            siro = by_id["cmpd_sirolimus"]
            erlo = by_id["cmpd_erlotinib"]
            assert siro.smiles_canonical is not None
            assert siro.inchikey == "QFJCFFKZVLNPSU-NXLGMZPFSA-N"
            assert siro.known_target_kinase_families.get("MTOR") == "ser_thr"
            assert "P42345" in siro.known_target_uniprot_ids.get("MTOR", [])
            assert erlo.known_target_kinase_families.get("EGFR") == "tyrosine"
            assert "P00533" in erlo.known_target_uniprot_ids.get("EGFR", [])

            # Mode B
            res_b = await client.call_tool(
                "reverse_disease_signature",
                {
                    "pack_id": "mcp_v2_comm",
                    "lfc_map": mcp_v2_env["sig_lfc"],
                    "modalities": ["small_molecule"],
                    "top_k": 5,
                },
            )
            assert not res_b.is_error
            assert all("provenance" not in item for item in res_b.structured_content["results"])
            parsed_b = ScreeningResponseV2.model_validate(res_b.structured_content)
            assert parsed_b.results[0].perturbation_id == "cmpd_sirolimus"

            # Mode C active target & inert abstention
            res_c = await client.call_tool(
                "find_target_modulators",
                {
                    "pack_id": "mcp_v2_comm",
                    "target_genes": ["CD274"],
                    "direction": "down",
                    "top_k": 5,
                },
            )
            assert not res_c.is_error
            parsed_c = ScreeningResponseV2.model_validate(res_c.structured_content)
            assert parsed_c.results[0].perturbation_id == "cmpd_sirolimus"

            res_gpnmb = await client.call_tool(
                "find_target_modulators",
                {
                    "pack_id": "mcp_v2_comm",
                    "target_genes": ["GPNMB"],
                    "direction": "up",
                    "top_k": 5,
                },
            )
            assert not res_gpnmb.is_error
            parsed_gpnmb = ScreeningResponseV2.model_validate(res_gpnmb.structured_content)
            assert parsed_gpnmb.confidence.status == "abstain"
            assert parsed_gpnmb.results == []

            # Upper bounds (Ajuste #2): top_k > 100 and max_matched_genes > 100 rejected cleanly.
            err_k = await client.call_tool(
                "reverse_disease_signature",
                {"pack_id": "mcp_v2_comm", "lfc_map": mcp_v2_env["sig_lfc"], "top_k": 101},
                raise_on_error=False,
            )
            assert err_k.is_error
            err_mg = await client.call_tool(
                "reverse_disease_signature",
                {
                    "pack_id": "mcp_v2_comm",
                    "lfc_map": mcp_v2_env["sig_lfc"],
                    "max_matched_genes": 101,
                },
                raise_on_error=False,
            )
            assert err_mg.is_error


@pytest.mark.asyncio
async def test_mcp_v2_o1_explain_match_modes_abc(
    mcp_v2_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove explain_match is strictly O(1) for Modes A, B, and C (artifact & explicit args)."""
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(sdk, report_dir=mcp_v2_env["report_dir"])
        async with fastmcp.Client(server) as client:
            scr_a = ScreeningResponseV2.model_validate(
                (
                    await client.call_tool(
                        "search_phenocopies",
                        {"pack_id": "mcp_v2_comm", "gene_symbol": "MTOR", "top_k": 3},
                    )
                ).structured_content
            )
            scr_b = ScreeningResponseV2.model_validate(
                (
                    await client.call_tool(
                        "reverse_disease_signature",
                        {"pack_id": "mcp_v2_comm", "lfc_map": mcp_v2_env["sig_lfc"], "top_k": 3},
                    )
                ).structured_content
            )
            scr_c = ScreeningResponseV2.model_validate(
                (
                    await client.call_tool(
                        "find_target_modulators",
                        {"pack_id": "mcp_v2_comm", "target_genes": ["CD274"], "direction": "down"},
                    )
                ).structured_content
            )

            # Forbid any full-catalog scan during explain_match!
            def _forbid_full_scan(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("Full-catalog scan forbidden inside O(1) explain_match!")

            monkeypatch.setattr(PackScorerV2, "search_phenocopies", _forbid_full_scan)
            monkeypatch.setattr(PackScorerV2, "reverse_disease_signature", _forbid_full_scan)
            monkeypatch.setattr(PackScorerV2, "find_target_modulators", _forbid_full_scan)

            # Via artifact_id (Modes A, B, C)
            for aid, expected_mode in (
                (scr_a.artifact_id, "mode_a_phenocopy"),
                (scr_b.artifact_id, "mode_b_reversal"),
                (scr_c.artifact_id, "mode_c_target_modulation"),
            ):
                res = await client.call_tool(
                    "explain_match",
                    {"candidate_id": "cmpd_sirolimus", "artifact_id": aid},
                )
                assert not res.is_error
                parsed = ExplainMatchResponseV2.model_validate(res.structured_content)
                assert parsed.mode == expected_mode
                assert parsed.artifact_id and parsed.artifact_id.startswith("exp_")
                assert parsed.provenance.air_gapped is True

            # Via explicit query args (Modes A, B, C)
            for kwargs, expected_mode in (
                (
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "pack_id": "mcp_v2_comm",
                        "gene_symbol": "MTOR",
                    },
                    "mode_a_phenocopy",
                ),
                (
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "pack_id": "mcp_v2_comm",
                        "lfc_map": mcp_v2_env["sig_lfc"],
                    },
                    "mode_b_reversal",
                ),
                (
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "pack_id": "mcp_v2_comm",
                        "target_genes": ["CD274"],
                        "target_direction": "down",
                    },
                    "mode_c_target_modulation",
                ),
            ):
                res = await client.call_tool("explain_match", kwargs)
                assert not res.is_error
                parsed = ExplainMatchResponseV2.model_validate(res.structured_content)
                assert parsed.mode == expected_mode


@pytest.mark.asyncio
async def test_mcp_v2_air_gapped_zero_socket_and_opt_in_online_enrichment(
    mcp_v2_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove 0 outbound sockets by default & under --offline; verify opt-in online respx mock."""
    # 1) Hard air-gapped 0-socket enforcement across ALL tools + offline override (Ajuste #3).
    with monkeypatch.context() as mp:

        def _forbid_network(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Outbound network/socket forbidden in air-gapped MCP v2!")

        # Patch socket.socket.__init__ rather than replacing the socket.socket class so
        # Windows ProactorEventLoop's existing self-pipe isinstance(..., socket.socket) stays valid.
        mp.setattr(socket.socket, "__init__", _forbid_network)
        mp.setattr(socket, "create_connection", _forbid_network)
        mp.setattr(httpx.Client, "send", _forbid_network)
        mp.setattr(httpx.AsyncClient, "send", _forbid_network)

        with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
            server = create_mcp_server_v2(sdk, report_dir=mcp_v2_env["report_dir"])
            async with fastmcp.Client(server) as client:
                await client.call_tool("list_packs", {"include_remote": False})
                res_a = await client.call_tool(
                    "search_phenocopies",
                    {"pack_id": "mcp_v2_comm", "gene_symbol": "MTOR", "top_k": 3},
                )
                assert not res_a.is_error
                res_b = await client.call_tool(
                    "reverse_disease_signature",
                    {"pack_id": "mcp_v2_comm", "lfc_map": mcp_v2_env["sig_lfc"], "top_k": 3},
                )
                assert not res_b.is_error
                scr_id = res_b.structured_content["artifact_id"]

                res_c = await client.call_tool(
                    "find_target_modulators",
                    {"pack_id": "mcp_v2_comm", "target_genes": ["CD274"], "direction": "down"},
                )
                assert not res_c.is_error

                # Default offline explain_match
                res_exp = await client.call_tool(
                    "explain_match",
                    {"candidate_id": "cmpd_sirolimus", "artifact_id": scr_id},
                )
                assert not res_exp.is_error
                exp_id = res_exp.structured_content["artifact_id"]

                # Offline server ignores online enrichment request without opening any socket!
                res_exp_off = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "artifact_id": scr_id,
                        "enrichment_provider": "enrichr",
                        "include_literature": True,
                    },
                )
                assert not res_exp_off.is_error
                parsed_off = ExplainMatchResponseV2.model_validate(res_exp_off.structured_content)
                assert parsed_off.provenance.air_gapped is True
                assert parsed_off.enrichment_external is not None
                assert parsed_off.enrichment_external["status"] == "offline"
                assert parsed_off.literature_external is not None
                assert parsed_off.literature_external["status"] == "offline"

                res_rep = await client.call_tool(
                    "export_report",
                    {
                        "artifact_id": scr_id,
                        "explanation_artifact_id": exp_id,
                        "filename_slug": "airgapped_report.html",
                    },
                )
                assert not res_rep.is_error

    # 2) Opt-in online explain_match with mocked respx verifies privacy notice & air_gapped=False.
    cache_db = mcp_v2_env["tmp_path"] / "enrichment_cache.sqlite"
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(ENRICHR_ADD_LIST_URL).mock(
            return_value=httpx.Response(200, json={"userListId": 4242, "shortId": "abc123"})
        )
        mock_router.get(ENRICHR_ENRICH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "MSigDB_Hallmark_2020": [
                        [1, "MTORC1 Signaling", 1e-5, 2.5, 18.0, ["MTOR", "MYC"], 1e-4, 0.0, 0.0]
                    ]
                },
            )
        )
        mock_router.get(EUROPE_PMC_SEARCH_URL).mock(
            return_value=httpx.Response(
                200,
                json={
                    "version": "6.9",
                    "hitCount": 1,
                    "resultList": {
                        "result": [
                            {
                                "id": "38000001",
                                "source": "MED",
                                "pmid": "38000001",
                                "title": "Sirolimus inhibits MTOR signaling",
                                "pubYear": "2025",
                            }
                        ]
                    },
                },
            )
        )
        enr_client = EnrichmentClient(
            cache=EnrichmentCache(cache_db),
            min_interval_s=0.0,
            offline=False,
        )
        async with PhenoCel(
            pack_root=mcp_v2_env["pack_root"],
            offline=False,
            enrichment_client=enr_client,
        ) as sdk_online:
            server_online = create_mcp_server_v2(sdk_online, report_dir=mcp_v2_env["report_dir"])
            async with fastmcp.Client(server_online) as client:
                res_online = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "pack_id": "mcp_v2_comm",
                        "lfc_map": mcp_v2_env["sig_lfc"],
                        "enrichment_provider": "enrichr",
                        "include_literature": True,
                    },
                )
                assert not res_online.is_error
                parsed_on = ExplainMatchResponseV2.model_validate(res_online.structured_content)
                assert parsed_on.provenance.air_gapped is False
                assert parsed_on.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
                assert parsed_on.enrichment_external is not None
                assert parsed_on.enrichment_external["status"] == "ok"
                assert parsed_on.literature_external is not None
                assert parsed_on.literature_external["status"] == "ok"
        await enr_client.aclose()


@pytest.mark.asyncio
async def test_mcp_v2_simulate_perturbation_token_budget_stage1_tara_and_downstream(
    mcp_v2_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify <=4 KB 19,720-gene simulation summary, Stage-1-only Tara, O(1) explain & report."""
    spec_ood = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="mcp_v2_comm",
        drug_name="COMPOUND_001",
        smiles="CC1=CC=C(C=C1)C(=O)N",
        concentration_um=0.5,
    )
    predictor_full = _Mock19KPredictor(
        anchor_genes=mcp_v2_env["genes"],
        up_genes=mcp_v2_env["sig_up_genes"],
        down_genes=mcp_v2_env["sig_dn_genes"],
        stage1_only=False,
    )
    store = SessionArtifactStore(max_entries=32)

    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(
            sdk,
            artifact_store=store,
            report_dir=mcp_v2_env["report_dir"],
            predictor=predictor_full,
        )
        async with fastmcp.Client(server) as client:
            res_sim = await client.call_tool(
                "simulate_perturbation",
                {
                    "spec": spec_ood.model_dump(mode="json"),
                    "predictor_id": "mock-cellgemma",
                    "domain_status": "zero_shot_OOD",
                    "search_index": False,
                },
            )
            assert not res_sim.is_error
            payload_bytes = json.dumps(res_sim.structured_content).encode("utf-8")
            assert len(payload_bytes) <= 4096, f"Payload exceeded 4 KB: {len(payload_bytes)} B"
            assert "predicted_lfc" not in res_sim.structured_content

            parsed_sim = SimulationSummaryResponse.model_validate(res_sim.structured_content)
            sim_id = parsed_sim.artifact_handle.artifact_id
            assert sim_id.startswith("sim_")
            assert parsed_sim.artifact_handle.n_genes_measured == 19_720
            assert parsed_sim.artifact_handle.expires_policy == "session_lru_32"
            assert parsed_sim.provenance.domain_status == "zero_shot_OOD"
            assert parsed_sim.provenance.evidence_tier == "virtual_cell_gpu"

            # Downstream screening via simulation_artifact_id without round-tripping 19K genes.
            res_rev = await client.call_tool(
                "reverse_disease_signature",
                {
                    "pack_id": "mcp_v2_comm",
                    "simulation_artifact_id": sim_id,
                    "direction": "mimic",
                    "modalities": ["small_molecule"],
                    "top_k": 5,
                },
            )
            assert not res_rev.is_error
            parsed_rev = ScreeningResponseV2.model_validate(res_rev.structured_content)
            assert parsed_rev.provenance.evidence_tier == "virtual_cell_gpu"
            assert parsed_rev.provenance.predictor_id == "mock-cellgemma"
            assert parsed_rev.results[0].perturbation_id == "cmpd_sirolimus"

            # Downstream O(1) explain_match on sim_id preserves virtual_cell_gpu provenance!
            def _forbid_scan(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("Full-catalog scan forbidden in O(1) sim explain_match!")

            with monkeypatch.context() as mp:
                mp.setattr(PackScorerV2, "search_phenocopies", _forbid_scan)
                mp.setattr(PackScorerV2, "reverse_disease_signature", _forbid_scan)
                mp.setattr(PackScorerV2, "find_target_modulators", _forbid_scan)

                res_exp = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "artifact_id": sim_id,
                        "pack_id": "mcp_v2_comm",
                        "direction": "mimic",
                    },
                )
                assert not res_exp.is_error
                parsed_exp = ExplainMatchResponseV2.model_validate(res_exp.structured_content)
                assert parsed_exp.provenance.evidence_tier == "virtual_cell_gpu"
                assert parsed_exp.provenance.predictor_id == "mock-cellgemma"
                assert parsed_exp.provenance.domain_status == "zero_shot_OOD"

            # Downstream export_report on sim_id into sandbox.
            res_rep = await client.call_tool(
                "export_report",
                {"artifact_id": sim_id, "filename_slug": "sim_compound_001.html"},
            )
            assert not res_rep.is_error
            parsed_rep = ExportReportResponseV2.model_validate(res_rep.structured_content)
            out_file = Path(parsed_rep.output_path)
            assert out_file.is_file()
            assert out_file.parent == mcp_v2_env["report_dir"].resolve()

    # Stage-1-only Tara simulation (stage2_status="not_measured") with search_index=True.
    predictor_s1 = _Mock19KPredictor(
        anchor_genes=mcp_v2_env["genes"],
        up_genes=mcp_v2_env["sig_up_genes"],
        down_genes=mcp_v2_env["sig_dn_genes"],
        stage1_only=True,
    )
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server_s1 = create_mcp_server_v2(
            sdk,
            report_dir=mcp_v2_env["report_dir"],
            predictor=predictor_s1,
        )
        async with fastmcp.Client(server_s1) as client:
            res_s1 = await client.call_tool(
                "simulate_perturbation",
                {
                    "spec": spec_ood.model_dump(mode="json"),
                    "predictor_id": "mock-cellgemma",
                    "search_index": True,
                    "search_pack_id": "mcp_v2_comm",
                    "search_direction": "mimic",
                    "top_k": 5,
                },
            )
            assert not res_s1.is_error
            parsed_s1 = SimulationSummaryResponse.model_validate(res_s1.structured_content)
            assert parsed_s1.artifact_handle.n_genes_measured == 0
            assert parsed_s1.search_summary is not None
            assert parsed_s1.search_summary.provenance.evidence_tier == "virtual_cell_gpu"
            assert any("not_measured" in w for w in parsed_s1.warnings)


@pytest.mark.asyncio
async def test_mcp_v2_export_report_sandbox_and_traversal_blocking(
    mcp_v2_env: dict[str, Any],
) -> None:
    """Verify sandboxed HTML export with explanation_artifact_id and traversal rejection."""
    report_dir: Path = mcp_v2_env["report_dir"]
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(sdk, report_dir=report_dir)
        async with fastmcp.Client(server) as client:
            scr = ScreeningResponseV2.model_validate(
                (
                    await client.call_tool(
                        "reverse_disease_signature",
                        {"pack_id": "mcp_v2_comm", "lfc_map": mcp_v2_env["sig_lfc"], "top_k": 3},
                    )
                ).structured_content
            )
            exp = ExplainMatchResponseV2.model_validate(
                (
                    await client.call_tool(
                        "explain_match",
                        {"candidate_id": "cmpd_sirolimus", "artifact_id": scr.artifact_id},
                    )
                ).structured_content
            )

            # Valid export with embedded explanation
            res_ok = await client.call_tool(
                "export_report",
                {
                    "artifact_id": scr.artifact_id,
                    "explanation_artifact_id": exp.artifact_id,
                    "filename_slug": "mtor_dossier.html",
                    "title": "MCP v2 Explained Dossier",
                },
            )
            assert not res_ok.is_error
            parsed_ok = ExportReportResponseV2.model_validate(res_ok.structured_content)
            html_path = Path(parsed_ok.output_path)
            assert html_path.is_file()
            assert html_path.parent == report_dir.resolve()
            raw_html = html_path.read_bytes()
            assert b"\r\n" not in raw_html
            html_txt = raw_html.decode("utf-8")
            assert "MCP v2 Explained Dossier" in html_txt
            assert "Sirolimus" in html_txt

            # Traversal & reserved-name attacks over MCP tool write 0 files outside sandbox.
            outside_before = set(mcp_v2_env["tmp_path"].iterdir())
            for bad_slug in (
                "../escape.html",
                "..\\escape.html",
                "/tmp/evil.html",
                "NUL.html",
                "CON.a.html",
            ):
                err = await client.call_tool(
                    "export_report",
                    {"artifact_id": scr.artifact_id, "filename_slug": bad_slug},
                    raise_on_error=False,
                )
                assert err.is_error
            assert set(mcp_v2_env["tmp_path"].iterdir()) == outside_before
            assert not (mcp_v2_env["tmp_path"] / "escape.html").exists()


@pytest.mark.asyncio
async def test_mcp_v2_event_loop_non_blocking_via_asyncio_to_thread(
    mcp_v2_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prove blocking SDK work runs in worker threads without freezing the asyncio event loop."""
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        orig_reverse = sdk.reverse

        def _slow_reverse(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.18)
            return orig_reverse(*args, **kwargs)

        monkeypatch.setattr(sdk, "reverse", _slow_reverse)
        server = create_mcp_server_v2(sdk, report_dir=mcp_v2_env["report_dir"])

        ticks = 0
        stop_event = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal ticks
            while not stop_event.is_set():
                ticks += 1
                await asyncio.sleep(0.015)

        async with fastmcp.Client(server) as client:
            hb_task = asyncio.create_task(_heartbeat())
            try:
                res = await client.call_tool(
                    "reverse_disease_signature",
                    {"pack_id": "mcp_v2_comm", "lfc_map": mcp_v2_env["sig_lfc"], "top_k": 3},
                )
            finally:
                stop_event.set()
                await hb_task

        assert not res.is_error
        assert ticks >= 5, f"Event loop blocked during SDK call (only {ticks} ticks)"


@pytest.mark.asyncio
async def test_r2_block2_sim_search_phenocopies_then_o1_explain_preserves_mode_and_polarity(
    mcp_v2_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test (R2 BLOCK-2): simulate -> search_phenocopies -> explain_match (no dir)."""
    spec_ood = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="mcp_v2_comm",
        drug_name="COMPOUND_001",
        smiles="CC1=CC=C(C=C1)C(=O)N",
        concentration_um=0.5,
    )
    predictor_full = _Mock19KPredictor(
        anchor_genes=mcp_v2_env["genes"],
        up_genes=mcp_v2_env["sig_up_genes"],
        down_genes=mcp_v2_env["sig_dn_genes"],
        stage1_only=False,
    )
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server = create_mcp_server_v2(
            sdk,
            report_dir=mcp_v2_env["report_dir"],
            predictor=predictor_full,
        )
        async with fastmcp.Client(server) as client:
            res_sim = await client.call_tool(
                "simulate_perturbation",
                {
                    "spec": spec_ood.model_dump(mode="json"),
                    "predictor_id": "mock-cellgemma",
                    "search_index": False,
                },
            )
            assert not res_sim.is_error
            sim_id = SimulationSummaryResponse.model_validate(
                res_sim.structured_content
            ).artifact_handle.artifact_id

            # Mode A search_phenocopies via simulation_artifact_id (default direction='mimic').
            res_mode_a = await client.call_tool(
                "search_phenocopies",
                {
                    "pack_id": "mcp_v2_comm",
                    "simulation_artifact_id": sim_id,
                    "modalities": ["small_molecule"],
                    "top_k": 5,
                },
            )
            assert not res_mode_a.is_error
            parsed_a = ScreeningResponseV2.model_validate(res_mode_a.structured_content)
            assert parsed_a.mode == "mode_a_phenocopy"
            assert parsed_a.artifact_id is not None
            assert parsed_a.results[0].perturbation_id == "cmpd_sirolimus"
            assert parsed_a.results[0].tau_score > 0.0

            # O(1) explain_match with direction OMITTED must inherit mode_a_phenocopy + mimic!
            def _forbid_scan(*_args: Any, **_kwargs: Any) -> Any:
                raise AssertionError("Full-catalog scan forbidden in O(1) explain_match!")

            with monkeypatch.context() as mp:
                mp.setattr(PackScorerV2, "search_phenocopies", _forbid_scan)
                mp.setattr(PackScorerV2, "reverse_disease_signature", _forbid_scan)
                mp.setattr(PackScorerV2, "find_target_modulators", _forbid_scan)

                res_exp = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "cmpd_sirolimus",
                        "artifact_id": parsed_a.artifact_id,
                    },
                )
                assert not res_exp.is_error
                parsed_exp = ExplainMatchResponseV2.model_validate(res_exp.structured_content)
                assert parsed_exp.mode == "mode_a_phenocopy"
                assert parsed_exp.candidate.tau_score > 0.0
                assert parsed_exp.confidence.status != "abstain"
                assert parsed_exp.provenance.evidence_tier == "virtual_cell_gpu"
                assert parsed_exp.provenance.predictor_id == "mock-cellgemma"

    # Also verify Stage-1-only Mode A screening preserves mode == "mode_a_phenocopy".
    predictor_s1 = _Mock19KPredictor(
        anchor_genes=mcp_v2_env["genes"],
        up_genes=mcp_v2_env["sig_up_genes"],
        down_genes=mcp_v2_env["sig_dn_genes"],
        stage1_only=True,
    )
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server_s1 = create_mcp_server_v2(
            sdk,
            report_dir=mcp_v2_env["report_dir"],
            predictor=predictor_s1,
        )
        async with fastmcp.Client(server_s1) as client:
            res_sim_s1 = await client.call_tool(
                "simulate_perturbation",
                {"spec": spec_ood.model_dump(mode="json"), "search_index": False},
            )
            sim_s1_id = SimulationSummaryResponse.model_validate(
                res_sim_s1.structured_content
            ).artifact_handle.artifact_id
            res_s1_a = await client.call_tool(
                "search_phenocopies",
                {
                    "pack_id": "mcp_v2_comm",
                    "simulation_artifact_id": sim_s1_id,
                    "allow_low_signal": True,
                },
            )
            assert not res_s1_a.is_error
            parsed_s1_a = ScreeningResponseV2.model_validate(res_s1_a.structured_content)
            assert parsed_s1_a.mode == "mode_a_phenocopy"


@pytest.mark.asyncio
async def test_r2_warn1_offline_blocks_remote_predictor_and_warn2_no_mkdir_on_bad_artifact(
    mcp_v2_env: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Regression tests (R2 WARN-1 & WARN-2): offline blocks remote_http; bad artifact no mkdir."""

    class _RemoteBackendStub:
        backend_type = "remote_http"

    class _RemotePredictorStub:
        predictor_id = "remote-stub"
        evidence_tier = "virtual_cell_gpu"
        license_tier = "commercial_safe"
        upstream_license = "Apache-2.0"
        backend = _RemoteBackendStub()

        async def predict(self, _request: Any) -> Any:
            raise AssertionError("predict() must NOT execute for remote_http in offline mode!")

        async def aclose(self) -> None:
            return None

    class _PermissionDeniedPredictorStub:
        predictor_id = "nc-stub"
        evidence_tier = "virtual_cell_gpu"
        license_tier = "academic_nc"
        upstream_license = "CC-BY-NC-4.0"

        async def predict(self, _request: Any) -> Any:
            raise PermissionError("academic_nc predictor requires allow_non_commercial=True")

        async def aclose(self) -> None:
            return None

    spec = PerturbationSpecV2(
        modality="small_molecule",
        pack_id="mcp_v2_comm",
        drug_name="COMPOUND_001",
        smiles="CCO",
        concentration_um=0.5,
    )

    # WARN-1a: offline=True blocks remote_http backend cleanly via ToolError (0 predict calls).
    uncreated_report_dir = tmp_path / "should_not_be_created_on_error"
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server_remote = create_mcp_server_v2(
            sdk,
            report_dir=uncreated_report_dir,
            predictor=_RemotePredictorStub(),
        )
        async with fastmcp.Client(server_remote) as client:
            err_off = await client.call_tool(
                "simulate_perturbation",
                {"spec": spec.model_dump(mode="json")},
                raise_on_error=False,
            )
            assert err_off.is_error
            assert "offline" in err_off.content[0].text.lower()

            # WARN-2: export_report with nonexistent artifact_id must NOT create report_dir!
            err_missing = await client.call_tool(
                "export_report",
                {"artifact_id": "scr_does_not_exist", "filename_slug": "out.html"},
                raise_on_error=False,
            )
            assert err_missing.is_error
            assert not uncreated_report_dir.exists()

    # WARN-1b: PermissionError from academic_nc predictor maps cleanly to ToolError.
    with PhenoCel(pack_root=mcp_v2_env["pack_root"], offline=True) as sdk:
        server_nc = create_mcp_server_v2(
            sdk,
            report_dir=mcp_v2_env["report_dir"],
            predictor=_PermissionDeniedPredictorStub(),
        )
        async with fastmcp.Client(server_nc) as client:
            err_nc = await client.call_tool(
                "simulate_perturbation",
                {"spec": spec.model_dump(mode="json")},
                raise_on_error=False,
            )
            assert err_nc.is_error
            assert "allow_non_commercial" in err_nc.content[0].text
