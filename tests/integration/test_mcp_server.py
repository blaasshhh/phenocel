"""End-to-end integration tests for the PhenoCel FastMCP server (6 tools + 5 resources)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import respx
from scipy import sparse

fastmcp = pytest.importorskip("fastmcp")

from phenocel.enrichment import (  # noqa: E402
    ENRICHR_ADD_LIST_URL,
    ENRICHR_ENRICH_URL,
    EUROPE_PMC_SEARCH_URL,
    THIRD_PARTY_PRIVACY_NOTICE,
    EnrichmentCache,
    EnrichmentClient,
)
from phenocel.index import ContextIndex, IndexRegistry  # noqa: E402
from phenocel.inference import (  # noqa: E402
    ForwardSimulator,
    InferenceCache,
    NullBackend,
    SamplingParams,
)
from phenocel.mcp.resources import (  # noqa: E402
    CONTEXT_METADATA_URI_TEMPLATE,
    DOCS_BIOMCP_URI,
    DOCS_CONTEXTS_URI,
    DOCS_GUARDRAILS_URI,
    INDICES_CATALOG_URI,
)
from phenocel.mcp.server import create_mcp_server  # noqa: E402
from phenocel.mcp.service import PhenoCelService  # noqa: E402
from phenocel.schemas import (  # noqa: E402
    RESEARCH_USE_ONLY_NOTICE,
    ExplainMatchResponse,
    ExportReportResponse,
    PerturbationSpec,
    ScreeningResponse,
    SimulationResponse,
)
from phenocel.scoring import DualSpaceScorer  # noqa: E402

from .conftest import (  # noqa: E402
    SCRIPTS_DIR,
    MockStage1Backend,
    build_integration_context_dir,
    build_synthetic_simulation_assets,
    make_assets_provider_for_vocab,
    make_stub_report_renderer,
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_null_distributions as bnd  # noqa: E402

EXPECTED_TOOLS = {
    "search_phenocopies",
    "reverse_disease_signature",
    "find_target_modulators",
    "simulate_perturbation",
    "explain_match",
    "export_report",
}

EXPECTED_STATIC_RESOURCES = {
    INDICES_CATALOG_URI,
    DOCS_CONTEXTS_URI,
    DOCS_GUARDRAILS_URI,
    DOCS_BIOMCP_URI,
}


@pytest.mark.asyncio
async def test_mcp_catalog_of_tools_resources_and_templates(
    integration_service: PhenoCelService,
) -> None:
    """Verify exact 6 tools, 4 static resources, 1 resource template, and snake_case MCP fields."""
    server = create_mcp_server(integration_service)
    async with fastmcp.Client(server) as client:
        tools = await client.list_tools()
        assert {tool.name for tool in tools} == EXPECTED_TOOLS
        for tool in tools:
            assert tool.output_schema is not None
            assert isinstance(tool.output_schema, dict)

        resources = await client.list_resources()
        res_by_uri = {str(res.uri): res for res in resources}
        assert set(res_by_uri.keys()) == EXPECTED_STATIC_RESOURCES
        assert res_by_uri[INDICES_CATALOG_URI].mime_type == "application/json"
        for doc_uri in (DOCS_CONTEXTS_URI, DOCS_GUARDRAILS_URI, DOCS_BIOMCP_URI):
            assert res_by_uri[doc_uri].mime_type == "text/markdown"

        templates = await client.list_resource_templates()
        assert len(templates) == 1
        assert templates[0].uri_template == CONTEXT_METADATA_URI_TEMPLATE
        assert templates[0].mime_type == "application/json"

        # Read static catalog resource.
        cat_contents = await client.read_resource(INDICES_CATALOG_URI)
        catalog = json.loads(cat_contents[0].text)
        assert catalog["index_version"] == "v0.1"
        assert catalog["offline"] is True
        assert {c["context_id"] for c in catalog["contexts"]} == {"tahoe_solid", "k562_aligned"}
        assert all(c["local_complete"] is True for c in catalog["contexts"])
        assert catalog["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE

        # Read all 3 documentation resources and verify verified S3B/S3C facts.
        ctx_md = (await client.read_resource(DOCS_CONTEXTS_URI))[0].text
        assert "12,142.0 -> 1,543.0" in ctx_md
        assert "17.2x" in ctx_md

        guard_md = (await client.read_resource(DOCS_GUARDRAILS_URI))[0].text
        assert "~49%" in guard_md
        assert "mean_expr >= 0.10" in guard_md
        assert "0.6353" in guard_md
        assert "0.5323" in guard_md
        assert "stage2_l2_norm" in guard_md
        assert "20.6%-21.1%" in guard_md
        assert "SigCom LINCS" in guard_md
        assert "Haldane `OR=4.48`" in guard_md
        assert "shared intrinsic `0.5 uM` Szalai scale" in guard_md
        assert "frac_cytotoxic_moa" in guard_md
        assert "Hit@50=100.0%" in guard_md
        assert "nf4" in guard_md and "int8" in guard_md

        biomcp_md = (await client.read_resource(DOCS_BIOMCP_URI))[0].text
        for token in (
            "BioMCP",
            "ClinicalTrials.gov",
            "biomcp-python==0.7.3",
            "think",
            "gene_getter",
            "drug_getter",
            "trial_searcher",
            "article_getter",
            "openfda_approval_searcher",
            "mcpServers",
        ):
            assert token in biomcp_md

        # Read template resources for both contexts.
        for ctx_id in ("tahoe_solid", "k562_aligned"):
            meta_contents = await client.read_resource(f"phenocel://contexts/{ctx_id}/metadata")
            meta = json.loads(meta_contents[0].text)
            assert meta["context_id"] == ctx_id
            assert meta["gene_vocab_omitted_for_context_budget"] is True
            assert len(meta["gene_vocab_sample"]) == 10
            assert meta["guardrail_thresholds"]["stress_alert_z"] == 2.0
            assert meta["guardrail_thresholds"]["stress_high_z"] == 3.0
            assert meta["guardrail_thresholds"]["promiscuity_alert_threshold"] == 0.15
            assert meta["research_use_only_notice"] == RESEARCH_USE_ONLY_NOTICE

        # Invalid context_id raises a clean MCP error.
        with pytest.raises(Exception, match="Unsupported context_id"):
            await client.read_resource("phenocel://contexts/invalid_ctx/metadata")


@pytest.mark.asyncio
async def test_mcp_mode_a_search_phenocopies(integration_service: PhenoCelService) -> None:
    """Verify Mode A CRISPR->Drug phenocopy discovery, chem metadata, and lineage guard."""
    server = create_mcp_server(integration_service)
    async with fastmcp.Client(server) as client:
        res = await client.call_tool(
            "search_phenocopies",
            {
                "gene_symbol": "abl1",
                "context_id": "k562_aligned",
                "direction": "mimic",
                "top_k": 5,
            },
        )
        assert not res.is_error
        parsed = ScreeningResponse.model_validate(res.structured_content)
        assert parsed.mode == "mode_a_phenocopy"
        assert parsed.results
        assert parsed.results[0].name == "drug-00"
        assert parsed.results[0].tau_score > 0.0
        assert parsed.provenance.context_id == "k562_aligned"
        assert parsed.provenance.domain_status == "in_distribution"
        assert parsed.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE
        # Adjustment #4: canonical SMILES and InChIKey exposed in CandidateDiagnostic.
        assert parsed.candidate_diagnostics[0].smiles_canonical is not None
        assert parsed.candidate_diagnostics[0].inchikey == "SYNTHDRUG00000-UHFFFAOYSA-N"

        # Lineage guard: CRISPR gene_symbol in tahoe_solid returns actionable ToolError.
        err = await client.call_tool(
            "search_phenocopies",
            {"gene_symbol": "ABL1", "context_id": "tahoe_solid"},
            raise_on_error=False,
        )
        assert err.is_error
        assert "k562_aligned" in err.content[0].text

        # Drug-to-drug reverse query on tahoe_solid recovers planted reverser drug-02.
        rev_res = await client.call_tool(
            "search_phenocopies",
            {
                "perturbation_id": "drug-00",
                "context_id": "tahoe_solid",
                "direction": "reverse",
                "top_k": 5,
            },
        )
        rev_parsed = ScreeningResponse.model_validate(rev_res.structured_content)
        assert rev_parsed.results[0].name == "drug-02"
        assert rev_parsed.results[0].tau_score < 0.0


@pytest.mark.asyncio
async def test_mcp_mode_b_reverse_disease_signature_lists_lfc_and_empty(
    integration_service: PhenoCelService,
    integration_tahoe_index: ContextIndex,
) -> None:
    """Verify Mode B discrete lists, LFC map, undersized warning, and empty-result provenance."""
    cols0, vals0 = integration_tahoe_index.stage1_row(0)
    up_genes = [
        integration_tahoe_index.gene_vocab[int(c)]
        for c, v in zip(cols0, vals0, strict=True)
        if v > 0
    ][:20]
    down_genes = [
        integration_tahoe_index.gene_vocab[int(c)]
        for c, v in zip(cols0, vals0, strict=True)
        if v < 0
    ][:20]

    server = create_mcp_server(integration_service)
    async with fastmcp.Client(server) as client:
        # Discrete gene lists (short signature -> undersized warning).
        res = await client.call_tool(
            "reverse_disease_signature",
            {
                "up_genes": [*up_genes, "NOT_A_REAL_GENE_XYZ"],
                "down_genes": down_genes,
                "context_id": "tahoe_solid",
                "top_k": 5,
            },
        )
        parsed = ScreeningResponse.model_validate(res.structured_content)
        assert parsed.mode == "mode_b_reversal"
        assert parsed.results[0].name == "drug-02"
        assert parsed.results[0].tau_score < 0.0
        assert parsed.diagnostics.undersized_signature is True
        assert parsed.diagnostics.missing_genes == ["NOT_A_REAL_GENE_XYZ"]
        assert any("Undersized query signature" in w for w in parsed.warnings)
        assert parsed.candidate_diagnostics[0].smiles_canonical is not None

        # Continuous LFC map.
        lfc_map = {g: 2.0 for g in up_genes}
        lfc_map.update({g: -2.0 for g in down_genes})
        lfc_res = await client.call_tool(
            "reverse_disease_signature",
            {"lfc_map": lfc_map, "context_id": "tahoe_solid", "top_k": 5},
        )
        lfc_parsed = ScreeningResponse.model_validate(lfc_res.structured_content)
        assert lfc_parsed.diagnostics.query_origin == "external_lfc"
        assert lfc_parsed.results[0].name == "drug-02"

        # Empty-result case still carries mandatory ProvenanceBlock and RUO notice.
        empty_res = await client.call_tool(
            "reverse_disease_signature",
            {
                "up_genes": up_genes,
                "down_genes": down_genes,
                "context_id": "tahoe_solid",
                "clinical_phases": ["NonExistentPhase"],
            },
        )
        empty_parsed = ScreeningResponse.model_validate(empty_res.structured_content)
        assert empty_parsed.results == []
        assert empty_parsed.candidate_diagnostics == []
        assert empty_parsed.provenance.context_id == "tahoe_solid"
        assert empty_parsed.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE


@pytest.mark.asyncio
async def test_mcp_mode_c_target_modulators_zero_neg_and_injected_basal(
    integration_registry: IndexRegistry,
) -> None:
    """Verify Mode C Zero-GPU n_negative_lfc_rows==0 warning and injected basal_expr_by_gene."""
    svc = PhenoCelService(
        registry=integration_registry,
        basal_expr_by_gene={"tahoe_solid": {"GPNMB": 0.001, "EGFR": 0.895}},
        offline=True,
    )
    try:
        server = create_mcp_server(svc)
        async with fastmcp.Client(server) as client:
            # GPNMB down -> 0 negative LFC rows + low basal (<0.10) warnings.
            down_res = await client.call_tool(
                "find_target_modulators",
                {"target_genes": ["GPNMB"], "direction": "down", "context_id": "tahoe_solid"},
            )
            down_parsed = ScreeningResponse.model_validate(down_res.structured_content)
            assert down_parsed.mode == "mode_c_target_modulation"
            assert down_parsed.results == []
            assert len(down_parsed.target_basal_summaries) == 1
            tbs = down_parsed.target_basal_summaries[0]
            assert tbs.gene == "GPNMB"
            assert tbs.n_negative_lfc_rows == 0
            assert tbs.basal_expr_source == "injected"
            assert tbs.basal_mean_expr == pytest.approx(0.001)
            assert tbs.warning is not None
            assert "0 negative Stage 2 LFC rows" in tbs.warning
            assert "basal_mean_expr=0.0010 < 0.10" in tbs.warning
            assert any("GPNMB" in w for w in down_parsed.warnings)
            assert down_parsed.provenance.context_id == "tahoe_solid"

            # GPNMB up -> recovers planted drug-05 as #1.
            up_res = await client.call_tool(
                "find_target_modulators",
                {"target_genes": ["GPNMB"], "direction": "up", "context_id": "tahoe_solid"},
            )
            up_parsed = ScreeningResponse.model_validate(up_res.structured_content)
            assert up_parsed.results[0].name == "drug-05"
            assert up_parsed.results[0].target_specificity_score is not None
            assert up_parsed.results[0].target_specificity_score > 0.0
            assert up_parsed.candidate_diagnostics[0].target_details[0].gene == "GPNMB"

            # EGFR down -> recovers planted drug-04 as #1 without low-basal warning.
            egfr_res = await client.call_tool(
                "find_target_modulators",
                {"target_genes": ["EGFR"], "direction": "down", "context_id": "tahoe_solid"},
            )
            egfr_parsed = ScreeningResponse.model_validate(egfr_res.structured_content)
            assert egfr_parsed.results[0].name == "drug-04"
            assert egfr_parsed.target_basal_summaries[0].basal_mean_expr == pytest.approx(0.895)
            assert egfr_parsed.target_basal_summaries[0].warning is None
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_mcp_simulate_perturbation_null_backend_actionable_error(
    integration_registry: IndexRegistry,
) -> None:
    """Verify NullBackend returns an actionable ToolError mentioning remote URL & local extra."""
    svc = PhenoCelService(
        registry=integration_registry,
        backend=NullBackend(),
        offline=True,
    )
    try:
        server = create_mcp_server(svc)
        spec = PerturbationSpec(
            modality="small_molecule",
            context_id="tahoe_solid",
            decoder_name="tahoe",
            drug_name="NovelCompound",
            smiles="CCO",
            concentration_um=0.5,
        )
        async with fastmcp.Client(server) as client:
            res = await client.call_tool(
                "simulate_perturbation",
                {"spec": spec.model_dump(mode="json"), "n_repeats": 2},
                raise_on_error=False,
            )
            assert res.is_error
            err_text = res.content[0].text
            assert "PHENOCEL_REMOTE_URL" in err_text
            assert "phenocel[inference-local]" in err_text
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_mcp_simulate_perturbation_search_index_exact_parity_adjustment_2(
    tmp_path: Path,
) -> None:
    """Verify Adjustment #2: simulating 5 repeats reproduces DualSpaceScorer.indexed_query(0) 1:1.

    Also proves naive ``signature_query(stage1_up, stage1_down)`` loses continuous multi-repeat
    weights ``w_bar`` on ``stage1_xcos``, and tests SQLite cache hits + nf4 precision warning.
    """
    ctx_dir = tmp_path / "v0.1" / "tahoe_solid"
    built = build_integration_context_dir(ctx_dir, context_id="tahoe_solid", seed=303)
    gene_vocab: list[str] = built["gene_vocab"]

    # Build 5 distinct repeats so w_bar has continuous multi-repeat consensus weights.
    rng = np.random.default_rng(777)
    base_up = list(rng.choice(gene_vocab[:200], size=170, replace=False))
    base_down = list(rng.choice(gene_vocab[200:], size=170, replace=False))
    repeat_texts: list[str] = []
    for rep in range(5):
        up_rep = list(base_up)
        down_rep = list(base_down)
        # Rotate top blocks across repeats to create non-uniform fractional w_bar weights.
        if rep > 0:
            shift = rep * 7
            up_rep = up_rep[shift:] + up_rep[:shift]
            down_rep = down_rep[shift:] + down_rep[:shift]
        tokens = [f"+{g}" for g in up_rep[: 155 + rep * 2]] + [
            f"-{g}" for g in down_rep[: 155 + rep * 2]
        ]
        repeat_texts.append(" ".join(tokens))

    spec = PerturbationSpec(
        modality="small_molecule",
        context_id="tahoe_solid",
        decoder_name="tahoe",
        drug_name="drug-00",
        smiles="CC(=O)OC1ccccc1",
        concentration_um=0.5,
    )
    assets = build_synthetic_simulation_assets(
        gene_vocab, context_id="tahoe_solid", decoder_name="tahoe", n_cells=5, seed=19
    )
    ref_backend = MockStage1Backend(repeat_texts, quantization="bf16")
    ref_sim = await ForwardSimulator(ref_backend, cache=None).simulate(
        spec, assets, params=SamplingParams(n_repeats=5), use_cache=False
    )

    # Plant exact ForwardSimulator outputs into row 0 and rebuild null distributions + manifest.
    stage1_dense = built["stage1_csr"].toarray().astype(np.float32)
    stage1_dense[0] = ref_sim.stage1_weights.astype(np.float32)
    stage1_dense[1] = stage1_dense[0] * np.float32(0.95)
    stage1_dense[2] = -stage1_dense[0] * np.float32(0.95)
    sparse.save_npz(ctx_dir / "stage1_ranks.npz", sparse.csr_matrix(stage1_dense))

    stage2_f16 = built["stage2_f16"].copy()
    stage2_f16[0] = np.asarray(ref_sim.prediction.predicted_lfc, dtype=np.float16)
    stage2_f16[1] = (stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    stage2_f16[2] = (-stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    np.save(ctx_dir / "stage2_lfc.npy", stage2_f16)
    bnd.build_null_distributions_for_context(ctx_dir, top_ns=(100, 150))

    registry = IndexRegistry(root=tmp_path, offline=True)
    inf_cache = InferenceCache(path=tmp_path / "sim_cache.sqlite")
    live_backend = MockStage1Backend(repeat_texts, quantization="bf16")
    svc = PhenoCelService(
        registry=registry,
        backend=live_backend,
        inference_cache=inf_cache,
        assets_provider=make_assets_provider_for_vocab(gene_vocab, seed=19),
        offline=True,
    )
    try:
        idx = ContextIndex.from_dir(ctx_dir, expected_context_id="tahoe_solid")
        try:
            scorer = DualSpaceScorer(idx)
            m = idx.n_perturbations
            server = create_mcp_server(svc)

            async with fastmcp.Client(server) as client:
                for metric in ("stage1_xsum", "stage1_xcos", "stage2_xsum", "stage2_xcos"):
                    idx_res = scorer.search(
                        scorer.indexed_query(0),
                        direction="mimic",
                        rank_metric=metric,
                        top_n=150,
                        top_k=m,
                        strict_sign=False,
                    )
                    idx_by_pid = {c.perturbation_id: c for c in idx_res.candidates}

                    mcp_res = await client.call_tool(
                        "simulate_perturbation",
                        {
                            "spec": spec.model_dump(mode="json"),
                            "n_repeats": 5,
                            "search_index": True,
                            "search_direction": "mimic",
                            "rank_metric": metric,
                            "top_n": 150,
                            "top_k": m,
                            "strict_sign": False,
                        },
                    )
                    assert not mcp_res.is_error
                    sim_resp = SimulationResponse.model_validate(mcp_res.structured_content)
                    assert sim_resp.prediction.provenance.domain_status == "zero_shot_OOD"
                    assert sim_resp.search_results is not None
                    sim_by_pid = {r.perturbation_id: r for r in sim_resp.search_results.results}

                    for pid, ref_cand in idx_by_pid.items():
                        got = sim_by_pid[pid]
                        assert got.stage1_xsum == pytest.approx(ref_cand.stage1_xsum, abs=1e-12)
                        assert got.stage1_xcos == pytest.approx(ref_cand.stage1_xcos, abs=1e-12)
                        assert got.stage2_xsum == pytest.approx(ref_cand.stage2_xsum, abs=1e-12)
                        assert got.stage2_xcos == pytest.approx(ref_cand.stage2_xcos, abs=1e-12)
                        assert got.stage2_spearman == pytest.approx(
                            ref_cand.stage2_spearman, abs=1e-12
                        )
                        assert got.tau_score == pytest.approx(ref_cand.tau_score, abs=1e-12)

                    # First call misses cache (5 repeats); subsequent calls hit cache 5/5.
                    if metric == "stage1_xsum":
                        assert sim_resp.cache_misses == 5
                        assert sim_resp.cache_hits == 0
                        assert live_backend.calls == 5
                    else:
                        assert sim_resp.cache_hits == 5
                        assert sim_resp.cache_misses == 0
                        assert sim_resp.prediction.provenance.cache_hit is True
                        assert live_backend.calls == 5

            # Confirm naive signature_query loses continuous w_bar fidelity on stage1_xcos.
            naive_q = scorer.signature_query(
                ref_sim.prediction.stage1_up, ref_sim.prediction.stage1_down
            )
            naive_res = scorer.search(
                naive_q,
                direction="mimic",
                rank_metric="stage1_xcos",
                top_n=150,
                top_k=m,
                strict_sign=False,
            )
            exact_res = scorer.search(
                scorer.indexed_query(0),
                direction="mimic",
                rank_metric="stage1_xcos",
                top_n=150,
                top_k=m,
                strict_sign=False,
            )
            naive_map = {c.perturbation_id: c.stage1_xcos for c in naive_res.candidates}
            exact_map = {c.perturbation_id: c.stage1_xcos for c in exact_res.candidates}
            max_naive_diff = max(
                abs((naive_map[pid] or 0.0) - (exact_map[pid] or 0.0)) for pid in exact_map
            )
            assert max_naive_diff > 1e-3
        finally:
            idx.close()
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_mcp_explain_match_gene_symbol_self_pair_offline_and_online_respx(
    integration_registry: IndexRegistry,
    tmp_path: Path,
) -> None:
    """Verify explain_match Adjustment #3/#4: gene_symbol, self-pair, offline, respx, SMILES."""
    # 1) Offline mode: zero HTTP traffic, deterministic status='offline', SMILES/InChIKey present.
    enr_cache = EnrichmentCache(path=tmp_path / "enr_cache.sqlite")
    enr_client = EnrichmentClient(cache=enr_cache, min_interval_s=0.0)
    offline_svc = PhenoCelService(
        registry=integration_registry,
        enrichment_client=enr_client,
        offline=True,
    )
    try:
        server = create_mcp_server(offline_svc)
        with respx.mock(assert_all_called=False) as router:
            add_route = router.post(ENRICHR_ADD_LIST_URL).mock(
                return_value=httpx.Response(500)
            )
            pmc_route = router.get(EUROPE_PMC_SEARCH_URL).mock(
                return_value=httpx.Response(500)
            )
            async with fastmcp.Client(server) as client:
                res = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "drug-00",
                        "gene_symbol": "ABL1",
                        "context_id": "k562_aligned",
                        "enrichment_provider": "enrichr",
                        "include_literature": True,
                    },
                )
                assert not res.is_error
                explained = ExplainMatchResponse.model_validate(res.structured_content)
                assert explained.query_label == "CRISPR:ABL1"
                assert explained.candidate.name == "drug-00"
                assert explained.enrichment is not None
                assert explained.enrichment["status"] == "offline"
                assert explained.literature is not None
                assert explained.literature["status"] == "offline"
                assert explained.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
                assert explained.broad_hub_metadata["smiles_canonical"] is not None
                assert explained.broad_hub_metadata["inchikey"] == "SYNTHDRUG00000-UHFFFAOYSA-N"
                assert (
                    explained.candidate_diagnostic.smiles_canonical
                    == explained.broad_hub_metadata["smiles_canonical"]
                )
                assert explained.candidate_diagnostic.inchikey == "SYNTHDRUG00000-UHFFFAOYSA-N"
                assert add_route.call_count == 0
                assert pmc_route.call_count == 0

                # Self-pair guard (Adjustment #3).
                self_err = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "crispr_ABL1",
                        "gene_symbol": "ABL1",
                        "context_id": "k562_aligned",
                        "enrichment_provider": "none",
                    },
                    raise_on_error=False,
                )
                assert self_err.is_error
                assert "self-pair" in self_err.content[0].text.lower()

                # Exactly one query source guard (Adjustment #3).
                multi_err = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "drug-00",
                        "gene_symbol": "ABL1",
                        "perturbation_id": "drug-01",
                        "context_id": "k562_aligned",
                        "enrichment_provider": "none",
                    },
                    raise_on_error=False,
                )
                assert multi_err.is_error
                assert "exactly one query source" in multi_err.content[0].text.lower()
    finally:
        offline_svc.close()

    # 2) Online mode with respx mocks (Enrichr text/html quirk + Europe PMC MED PMID).
    online_svc = PhenoCelService(
        registry=integration_registry,
        enrichment_client=enr_client,
        offline=False,
    )
    try:
        server = create_mcp_server(online_svc)
        with respx.mock(assert_all_called=True) as router:
            router.post(ENRICHR_ADD_LIST_URL).mock(
                return_value=httpx.Response(
                    200,
                    text=json.dumps({"userListId": 12345, "shortId": "abc"}),
                    headers={"Content-Type": "text/html"},
                )
            )
            router.get(ENRICHR_ENRICH_URL).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "MSigDB_Hallmark_2020": [
                            [
                                1,
                                "G2-M Checkpoint",
                                1e-5,
                                8.2,
                                90.5,
                                ["ABL1", "BCR"],
                                1e-4,
                                1e-5,
                                1e-4,
                            ]
                        ]
                    },
                )
            )
            router.get(EUROPE_PMC_SEARCH_URL).mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "version": "6.9",
                        "hitCount": 2,
                        "resultList": {
                            "result": [
                                {
                                    "id": "38000001",
                                    "source": "MED",
                                    "pmid": "38000001",
                                    "title": "ABL1 inhibition phenocopies CRISPRi in K562",
                                    "pubYear": "2025",
                                },
                                {
                                    "id": "PPR999",
                                    "source": "PPR",
                                    "title": "Preprint without MED PMID",
                                },
                            ]
                        },
                    },
                )
            )
            async with fastmcp.Client(server) as client:
                res = await client.call_tool(
                    "explain_match",
                    {
                        "candidate_id": "drug-00",
                        "gene_symbol": "ABL1",
                        "context_id": "k562_aligned",
                        "enrichment_provider": "enrichr",
                        "include_literature": True,
                    },
                )
                assert not res.is_error
                explained = ExplainMatchResponse.model_validate(res.structured_content)
                assert explained.enrichment is not None
                assert explained.enrichment["status"] == "ok"
                assert explained.enrichment["terms"][0]["term_name"] == "G2-M Checkpoint"
                assert explained.literature is not None
                assert explained.literature["status"] == "ok"
                assert explained.literature["hits"][0]["pmid"] == "38000001"
                assert explained.literature["hits"][1]["pmid"] is None
                assert explained.third_party_privacy_notice == THIRD_PARTY_PRIVACY_NOTICE
    finally:
        await enr_client.aclose()
        online_svc.close()


@pytest.mark.asyncio
async def test_mcp_chem_columns_missing_fallback_adjustment_4(tmp_path: Path) -> None:
    """Verify Adjustment #4 degrades cleanly to None when metadata.parquet omits chem columns."""
    build_integration_context_dir(
        tmp_path / "v0.1" / "tahoe_solid",
        context_id="tahoe_solid",
        seed=404,
        omit_chem_columns=True,
    )
    registry = IndexRegistry(root=tmp_path, offline=True)
    svc = PhenoCelService(registry=registry, offline=True)
    try:
        resp = svc.search_phenocopies(
            perturbation_id="drug-00",
            context_id="tahoe_solid",
            direction="mimic",
            top_k=3,
        )
        assert resp.candidate_diagnostics[0].smiles_canonical is None
        assert resp.candidate_diagnostics[0].inchikey is None

        explained = await svc.explain_match(
            candidate_id="drug-01",
            perturbation_id="drug-00",
            context_id="tahoe_solid",
            enrichment_provider="none",
        )
        assert explained.broad_hub_metadata["smiles_canonical"] is None
        assert explained.broad_hub_metadata["inchikey"] is None
    finally:
        svc.close()


@pytest.mark.asyncio
async def test_mcp_export_report_injected_renderer_and_s4b_boundary(
    integration_registry: IndexRegistry,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify export_report real S4B HTML export, custom renderer, and defensive S4B fallback."""
    external_asset_patterns = (
        re.compile(r"<script\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
        re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]?https?:", re.IGNORECASE),
        re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]?https?:", re.IGNORECASE),
    )

    # 1) Default real HTML export E2E without stub (standalone + with offline explanation).
    svc_default = PhenoCelService(registry=integration_registry, offline=True)
    try:
        screening = svc_default.search_phenocopies(
            gene_symbol="ABL1", context_id="k562_aligned", top_k=3
        )
        server_default = create_mcp_server(svc_default)
        standalone_html = tmp_path / "standalone.html"
        explained_html = tmp_path / "explained.html"
        async with fastmcp.Client(server_default) as client:
            res_standalone = await client.call_tool(
                "export_report",
                {
                    "payload": screening.model_dump(mode="json"),
                    "output_path": str(standalone_html),
                    "title": "ABL1 Standalone HTML Report",
                },
            )
            assert not res_standalone.is_error
            exp_standalone = ExportReportResponse.model_validate(res_standalone.structured_content)
            assert Path(exp_standalone.output_path) == standalone_html
            assert standalone_html.is_file()
            raw_standalone = standalone_html.read_bytes()
            assert b"\r\n" not in raw_standalone
            text_standalone = raw_standalone.decode("utf-8")
            assert RESEARCH_USE_ONLY_NOTICE in text_standalone
            assert "google/cellgemma-e4b" in text_standalone
            assert "string-db.org/cgi/network" in text_standalone
            assert "%0d" in text_standalone
            assert "species=9606" in text_standalone
            assert exp_standalone.n_results == len(screening.results)
            assert exp_standalone.context_id == "k562_aligned"
            assert exp_standalone.provenance_summary["model_id"] == "google/cellgemma-e4b"
            assert exp_standalone.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE
            for pat in external_asset_patterns:
                assert pat.search(text_standalone) is None

            explain_res = await client.call_tool(
                "explain_match",
                {
                    "candidate_id": screening.results[0].name,
                    "gene_symbol": "ABL1",
                    "context_id": "k562_aligned",
                    "enrichment_provider": "enrichr",
                    "include_literature": True,
                },
            )
            assert not explain_res.is_error
            explained_model = ExplainMatchResponse.model_validate(explain_res.structured_content)
            assert explained_model.enrichment is not None
            assert explained_model.enrichment["status"] == "offline"

            res_explained = await client.call_tool(
                "export_report",
                {
                    "payload": screening.model_dump(mode="json"),
                    "output_path": str(explained_html),
                    "title": "ABL1 Explained HTML Report",
                    "explanation": explain_res.structured_content,
                },
            )
            assert not res_explained.is_error
            exp_explained = ExportReportResponse.model_validate(res_explained.structured_content)
            assert Path(exp_explained.output_path) == explained_html
            assert explained_html.is_file()
            raw_explained = explained_html.read_bytes()
            assert b"\r\n" not in raw_explained
            text_explained = raw_explained.decode("utf-8")
            assert RESEARCH_USE_ONLY_NOTICE in text_explained
            assert "google/cellgemma-e4b" in text_explained
            assert "string-db.org/cgi/network" in text_explained
            assert "%0d" in text_explained
            assert "species=9606" in text_explained
            assert "offline" in text_explained.lower()
            for pat in external_asset_patterns:
                assert pat.search(text_explained) is None
    finally:
        svc_default.close()

    # 2) With injected custom report_renderer -> writes HTML and returns ExportReportResponse.
    captured: list[dict[str, Any]] = []
    svc_with_renderer = PhenoCelService(
        registry=integration_registry,
        report_renderer=make_stub_report_renderer(captured),
        offline=True,
    )
    try:
        server = create_mcp_server(svc_with_renderer)
        out_html = tmp_path / "report.html"
        async with fastmcp.Client(server) as client:
            res = await client.call_tool(
                "export_report",
                {
                    "payload": screening.model_dump(mode="json"),
                    "output_path": str(out_html),
                    "title": "ABL1 Phenocopy Dossier",
                },
            )
            assert not res.is_error
            exported = ExportReportResponse.model_validate(res.structured_content)
            assert Path(exported.output_path) == out_html
            assert out_html.is_file()
            assert "ABL1 Phenocopy Dossier" in out_html.read_text(encoding="utf-8")
            assert exported.n_results == len(screening.results)
            assert exported.context_id == "k562_aligned"
            assert exported.provenance_summary["model_id"] == "google/cellgemma-e4b"
            assert exported.research_use_only_notice == RESEARCH_USE_ONLY_NOTICE
            assert len(captured) == 1
            assert captured[0]["payload_type"] == "ScreeningResponse"
    finally:
        svc_with_renderer.close()

    # 3) Defensive NotImplementedError branch when html_export cannot be imported.
    monkeypatch.setitem(sys.modules, "phenocel.reports.html_export", None)
    svc_missing = PhenoCelService(registry=integration_registry, offline=True)
    try:
        server_missing = create_mcp_server(svc_missing)
        async with fastmcp.Client(server_missing) as client:
            err = await client.call_tool(
                "export_report",
                {
                    "payload": screening.model_dump(mode="json"),
                    "output_path": str(tmp_path / "missing.html"),
                },
                raise_on_error=False,
            )
            assert err.is_error
            assert "S4B" in err.content[0].text
    finally:
        svc_missing.close()


def test_service_get_context_index_caches_and_validates(
    integration_registry: IndexRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PhenoCelService.get_context_index returns cached ContextIndex and validates IDs."""
    load_calls = 0
    original_load = ContextIndex.load

    def _counting_load(*args: Any, **kwargs: Any) -> ContextIndex:
        nonlocal load_calls
        load_calls += 1
        return original_load(*args, **kwargs)

    monkeypatch.setattr(ContextIndex, "load", staticmethod(_counting_load))
    svc = PhenoCelService(registry=integration_registry, offline=True)
    try:
        idx1 = svc.get_context_index("tahoe_solid")
        idx2 = svc.get_context_index("tahoe_solid")
        assert idx1 is idx2
        assert idx1.context_id == "tahoe_solid"
        assert load_calls == 1

        with pytest.raises(ValueError, match="Unsupported context_id"):
            svc.get_context_index("invalid_ctx")  # type: ignore[arg-type]
    finally:
        svc.close()
