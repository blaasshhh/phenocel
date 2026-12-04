"""Shared Zero-GPU integration fixtures for MCP server, transport, and CLI tests."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from phenocel.index import ContextIndex, IndexRegistry
from phenocel.inference import (
    MODEL_ID,
    MODEL_REVISION,
    NumPyExpressionDecoder,
    SamplingParams,
    SimulationContextAssets,
    Stage1Generation,
)
from phenocel.mcp.service import PhenoCelService, ReportRenderer
from phenocel.schemas import (
    CONTEXT_LINEAGE_MAP,
    BackendType,
    ContextId,
    DecoderName,
    ExplainMatchResponse,
    MatchResult,
    Modality,
    QuantizationType,
    ScreeningResponse,
    SimulationResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_index_modal as bim  # noqa: E402
import build_null_distributions as bnd  # noqa: E402

SYNTHETIC_MODEL_REVISION = MODEL_REVISION


class MockStage1Backend:
    """Deterministic in-memory Stage 1 backend for CPU integration tests."""

    def __init__(
        self,
        outputs: Sequence[str],
        *,
        backend_type: BackendType = "remote_http",
        quantization: QuantizationType = "bf16",
        precision_warning: str | None = None,
    ) -> None:
        self._outputs: list[str] = list(outputs)
        self._backend_type: BackendType = backend_type
        self._quantization: QuantizationType = quantization
        self._precision_warning: str | None = precision_warning
        self.calls: int = 0
        self.batch_calls: int = 0
        self.closed: bool = False

    @property
    def backend_type(self) -> BackendType:
        return self._backend_type

    @property
    def model_id(self) -> str:
        return MODEL_ID

    @property
    def model_revision(self) -> str:
        return MODEL_REVISION

    @property
    def quantization(self) -> QuantizationType:
        return self._quantization

    @property
    def precision_warning(self) -> str | None:
        return self._precision_warning

    async def generate_stage1_batch(
        self,
        prompts: Sequence[str],
        params: SamplingParams,
    ) -> list[Stage1Generation]:
        _ = params
        self.batch_calls += 1
        self.calls += len(prompts)
        out: list[Stage1Generation] = []
        for idx, _prompt in enumerate(prompts):
            text = self._outputs[idx % len(self._outputs)]
            out.append(
                Stage1Generation(
                    raw_text=text,
                    finish_reason="eos_or_eot",
                    generated_tokens=len(text.split()),
                    latency_s=0.01,
                    backend_type=self._backend_type,
                    model_id=MODEL_ID,
                    model_revision=MODEL_REVISION,
                    quantization=self._quantization,
                    precision_warning=self._precision_warning,
                )
            )
        return out

    async def generate_stage1(self, prompt: str, params: SamplingParams) -> list[str]:
        gens = await self.generate_stage1_batch([prompt] * params.n_repeats, params)
        return [g.raw_text for g in gens]

    async def aclose(self) -> None:
        self.closed = True


def build_integration_context_dir(
    ctx_dir: Path,
    *,
    context_id: ContextId,
    n_drugs: int | None = None,
    n_crispr: int | None = None,
    n_genes: int = 400,
    version: str = "v0.1",
    seed: int = 42,
    omit_chem_columns: bool = False,
) -> dict[str, Any]:
    """Create a schema-exact 5-file synthetic PhenoCel context directory for integration tests.

    In ``tahoe_solid``, ``GPNMB`` has strictly non-negative Stage 2 LFCs across all drugs
    (``n_negative_lfc_rows == 0``), reproducing the empirical basal-zero soft-clamp regime
    observed in production ``v0.1`` indices while keeping positive modulation for ``up``.
    """
    if n_drugs is None and n_crispr is None:
        if context_id == "tahoe_solid":
            n_drugs, n_crispr = 16, 0
        else:
            n_drugs, n_crispr = 12, 4
    else:
        n_drugs = int(n_drugs or 0)
        n_crispr = int(n_crispr or 0)

    m = n_drugs + n_crispr
    rng = np.random.default_rng(seed)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    anchor_genes = [
        *bnd.SZALAI_STRESS_UP,
        *bnd.SZALAI_PROLIF_DOWN,
        "ABL1",
        "BCR",
        "HDAC1",
        "MTOR",
        "MYC",
        "EGFR",
        "GPNMB",
    ]
    unique_anchors = list(dict.fromkeys(anchor_genes))
    extra = [f"GENE{i:04d}" for i in range(n_genes - len(unique_anchors))]
    gene_vocab = sorted(unique_anchors + extra)
    g = len(gene_vocab)
    gene_to_col = {gene: idx for idx, gene in enumerate(gene_vocab)}

    stage1_dense = np.zeros((m, g), dtype=np.float32)
    for row in range(m):
        perm = rng.permutation(g)
        n_up = int(rng.integers(155, 175))
        n_down = int(rng.integers(155, 175))
        up_cols = perm[:n_up]
        down_cols = perm[n_up : n_up + n_down]
        up_w = (1.0 / np.log2(np.arange(1, n_up + 1, dtype=np.float64) + 1.0)).astype(np.float32)
        down_w = (-1.0 / np.log2(np.arange(1, n_down + 1, dtype=np.float64) + 1.0)).astype(
            np.float32
        )
        stage1_dense[row, up_cols] = up_w
        stage1_dense[row, down_cols] = down_w

    # Plant a clean mimic (row 1, 70% shared polarity) and reverser (row 2, 85% inverted polarity)
    # relative to row 0 without creating exact 3-way ceiling ties in a small M=16 null.
    row0_nz = np.flatnonzero(stage1_dense[0] != 0.0)
    keep_mimic = row0_nz[: int(len(row0_nz) * 0.70)]
    stage1_dense[1, keep_mimic] = stage1_dense[0, keep_mimic] * np.float32(0.95)
    keep_rev = row0_nz[: int(len(row0_nz) * 0.85)]
    stage1_dense[2, keep_rev] = -stage1_dense[0, keep_rev] * np.float32(0.95)

    # Plant pan-toxic drug triggering all 10 Szalai markers at row (n_drugs - 1).
    tox_row = n_drugs - 1
    stage1_dense[tox_row, :] = np.float32(0.0)
    for gene in bnd.SZALAI_STRESS_UP:
        stage1_dense[tox_row, gene_to_col[gene]] = np.float32(1.0)
    for gene in bnd.SZALAI_PROLIF_DOWN:
        stage1_dense[tox_row, gene_to_col[gene]] = np.float32(-1.0)

    if n_crispr > 0:
        stage1_dense[n_drugs] = stage1_dense[0] * np.float32(0.92)

    stage1_csr = sparse.csr_matrix(stage1_dense)
    sparse.save_npz(ctx_dir / "stage1_ranks.npz", stage1_csr)

    stage2_f16 = rng.normal(loc=0.0, scale=0.45, size=(m, g)).astype(np.float16)
    stage2_f16[1] = (stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    stage2_f16[2] = (-stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    if n_drugs >= 6:
        stage2_f16[4, :] = np.float16(0.0)
        stage2_f16[4, gene_to_col["EGFR"]] = np.float16(-1.5)
        stage2_f16[4, gene_to_col["GENE0000"]] = np.float16(0.05)
        stage2_f16[5, :] = np.float16(0.0)
        stage2_f16[5, gene_to_col["GPNMB"]] = np.float16(1.6)
        stage2_f16[5, gene_to_col["GENE0001"]] = np.float16(-0.05)
    # Clamp GPNMB strictly >= 0.0 across all rows in tahoe_solid to mirror v0.1 soft-clamp.
    if context_id == "tahoe_solid":
        gpnmb_col = gene_to_col["GPNMB"]
        stage2_f16[:, gpnmb_col] = np.maximum(np.float16(0.0005), stage2_f16[:, gpnmb_col])
    if n_crispr > 0:
        stage2_f16[n_drugs] = (stage2_f16[0].astype(np.float32) * 0.9).astype(np.float16)

    np.save(ctx_dir / "stage2_lfc.npy", stage2_f16)

    phase_cycle: tuple[str | None, ...] = ("Launched", "Phase 3", "Phase 2", None)
    crispr_genes = ("ABL1", "BCR", "HDAC1", "MTOR", "MYC", "TOP2A", "AURKB", "XPO1")
    rows_data: dict[str, list[Any]] = {
        "row_index": list(range(m)),
        "perturbation_id": [],
        "name": [],
        "benchmark_alias": [],
        "modality": [],
        "smiles_canonical": [],
        "inchikey": [],
        "concentration_um": [],
        "gene_target": [],
        "moa": [],
        "moa_list": [],
        "clinical_phase": [],
        "inclusion_tier": [],
        "known_targets": [],
        "merged_synonyms": [],
        "decoder_used": [],
        "n_valid_repeats": [5] * m,
        "stage1_nnz": [int(stage1_csr.indptr[i + 1] - stage1_csr.indptr[i]) for i in range(m)],
        "stage1_mean_directional_stability": [0.85] * m,
        "promiscuity_score": [0.0] * m,
        "viability_stress_score": [0.0] * m,
        "viability_stress_raw_cosine": [0.0] * m,
        "stress_genes_triggered": [[] for _ in range(m)],
        "l2_offtarget_norm": [0.0] * m,
        "stage2_l2_norm": [0.0] * m,
    }

    for i in range(n_drugs):
        ikey = f"SYNTHDRUG{i:05d}-UHFFFAOYSA-N"
        rows_data["perturbation_id"].append(f"drug_{ikey}")
        rows_data["name"].append(f"drug-{i:02d}")
        rows_data["benchmark_alias"].append(f"AliasDrug{i}" if i < 4 else None)
        rows_data["modality"].append("small_molecule")
        rows_data["smiles_canonical"].append(f"CC(=O)OC{i % 9 + 1}ccccc{i % 9 + 1}")
        rows_data["inchikey"].append(ikey)
        rows_data["concentration_um"].append(0.5)
        rows_data["gene_target"].append(None)
        moa_val = (
            "Bcr-Abl kinase inhibitor"
            if i in (0, 1)
            else ("HDAC inhibitor" if i in (2, 3) else None)
        )
        rows_data["moa"].append(moa_val)
        rows_data["moa_list"].append([moa_val] if moa_val is not None else [])
        rows_data["clinical_phase"].append(phase_cycle[i % len(phase_cycle)])
        tier = "core_clinical" if i < n_drugs - 1 else "benchmark_anchor"
        rows_data["inclusion_tier"].append(tier)
        rows_data["known_targets"].append(["ABL1", "BCR"] if i in (0, 1) else ["EGFR"])
        rows_data["merged_synonyms"].append([f"syn-unique-{i}"])
        rows_data["decoder_used"].append("tahoe")

    for j in range(n_crispr):
        gene = crispr_genes[j] if j < len(crispr_genes) else f"CRISPRG{j}"
        rows_data["perturbation_id"].append(f"crispr_{gene}")
        rows_data["name"].append(gene)
        rows_data["benchmark_alias"].append(None)
        rows_data["modality"].append("crispr_knockdown")
        rows_data["smiles_canonical"].append(None)
        rows_data["inchikey"].append(None)
        rows_data["concentration_um"].append(None)
        rows_data["gene_target"].append(gene)
        rows_data["moa"].append(None)
        rows_data["moa_list"].append([])
        rows_data["clinical_phase"].append(None)
        rows_data["inclusion_tier"].append("benchmark_anchor")
        rows_data["known_targets"].append([gene])
        rows_data["merged_synonyms"].append([])
        rows_data["decoder_used"].append("k562")

    schema = bim.get_metadata_parquet_schema()
    if omit_chem_columns:
        fields = [f for f in schema if f.name not in {"smiles_canonical", "inchikey"}]
        schema = pa.schema(fields)
    arrays = [pa.array(rows_data[field.name], type=field.type) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, ctx_dir / "metadata.parquet", compression="zstd", store_schema=True)

    manifest = {
        "index_version": version,
        "context_id": context_id,
        "cell_lineage": CONTEXT_LINEAGE_MAP[context_id],
        "model_id": MODEL_ID,
        "model_revision": SYNTHETIC_MODEL_REVISION,
        "serving_engine": "vllm==0.34.0",
        "quantization": "bf16",
        "concentration_um": 0.5,
        "n_repeats": 5,
        "n_perturbations": m,
        "n_drugs": n_drugs,
        "n_crispr": n_crispr,
        "n_genes": g,
        "decoders_used": ["tahoe"] if n_crispr == 0 else ["tahoe", "k562"],
        "stage1_dtype": "float32",
        "stage2_dtype": "float16",
        "gene_vocab": gene_vocab,
    }
    (ctx_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = bnd.build_null_distributions_for_context(ctx_dir, top_ns=(100, 150))
    return {
        "context_dir": ctx_dir,
        "gene_vocab": gene_vocab,
        "stage1_csr": stage1_csr,
        "stage2_f16": stage2_f16,
        "summary": summary,
    }


def build_synthetic_simulation_assets(
    gene_vocab: Sequence[str],
    *,
    context_id: ContextId = "tahoe_solid",
    decoder_name: DecoderName = "tahoe",
    n_cells: int = 5,
    seed: int = 7,
    szalai_ref_median: float | None = None,
    szalai_ref_scale: float | None = None,
) -> SimulationContextAssets:
    """Build real-decoder ``SimulationContextAssets`` using 12 KB fixture weights."""
    dec_dir = FIXTURES_DIR / "decoders" / ("k562" if decoder_name == "k562" else "tahoe")
    cfg = json.loads((dec_dir / "config.json").read_text(encoding="utf-8"))
    decoder = NumPyExpressionDecoder.from_safetensors(
        dec_dir / "model.safetensors",
        input_dim=int(cfg["input_dim"]),
        hidden_dims=tuple(int(x) for x in cfg["hidden_dims"]),
    )
    rng = np.random.default_rng(seed)
    genes_tuple = tuple(str(g).strip().upper() for g in gene_vocab)
    ctrl_cells = rng.uniform(0.05, 1.5, size=(n_cells, len(genes_tuple))).astype(np.float32)
    mean_delta = {g: 0.01 for g in genes_tuple}
    kg = {g: f"{g}\nSynthetic KG description for {g}." for g in genes_tuple}
    return SimulationContextAssets(
        context_id=context_id,
        decoder_name=decoder_name,
        native_genes=genes_tuple,
        output_genes=genes_tuple,
        output_native_indices=None,
        control_cells=ctrl_cells,
        mean_delta_global=mean_delta,
        decoder=decoder,
        kg_sentences=kg,
        szalai_ref_median=szalai_ref_median,
        szalai_ref_scale=szalai_ref_scale,
    )


def make_stub_report_renderer(
    captured: list[dict[str, Any]],
) -> ReportRenderer:
    """Create a deterministic stub HTML renderer verifying the S4A <-> S4B protocol."""

    def _render(
        payload: ScreeningResponse | SimulationResponse | list[MatchResult],
        output_path: Path,
        *,
        title: str,
        explanation: ExplainMatchResponse | None = None,
    ) -> Path:
        captured.append(
            {
                "payload_type": type(payload).__name__,
                "output_path": str(output_path),
                "title": title,
                "has_explanation": explanation is not None,
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            f"<!doctype html><html><head><title>{title}</title></head>"
            f"<body><h1>{title}</h1><p>Research-Use-Only</p></body></html>\n",
            encoding="utf-8",
            newline="\n",
        )
        return output_path

    return _render


@pytest.fixture
def integration_indices_root(tmp_path: Path) -> Path:
    """Build synthetic ``tahoe_solid`` and ``k562_aligned`` mini-indices under ``tmp_path``."""
    build_integration_context_dir(
        tmp_path / "v0.1" / "tahoe_solid",
        context_id="tahoe_solid",
        seed=101,
    )
    build_integration_context_dir(
        tmp_path / "v0.1" / "k562_aligned",
        context_id="k562_aligned",
        seed=202,
    )
    return tmp_path


@pytest.fixture
def integration_registry(integration_indices_root: Path) -> IndexRegistry:
    return IndexRegistry(root=integration_indices_root, offline=True)


@pytest.fixture
def integration_tahoe_index(integration_indices_root: Path) -> Iterator[ContextIndex]:
    idx = ContextIndex.from_dir(
        integration_indices_root / "v0.1" / "tahoe_solid",
        expected_context_id="tahoe_solid",
    )
    try:
        yield idx
    finally:
        idx.close()


@pytest.fixture
def integration_service(integration_registry: IndexRegistry) -> Iterator[PhenoCelService]:
    svc = PhenoCelService(registry=integration_registry, offline=True)
    try:
        yield svc
    finally:
        svc.close()


def make_assets_provider_for_vocab(
    gene_vocab: Sequence[str],
    *,
    seed: int = 7,
) -> Any:
    """Return an ``AssetsProvider`` callable backed by real 12 KB fixture decoders."""

    def _provider(
        context_id: ContextId,
        decoder_name: DecoderName,
        modality: Modality | None,
        szalai_ref_median: float | None,
        szalai_ref_scale: float | None,
    ) -> SimulationContextAssets:
        _ = modality
        return build_synthetic_simulation_assets(
            gene_vocab,
            context_id=context_id,
            decoder_name=decoder_name,
            n_cells=5,
            seed=seed,
            szalai_ref_median=szalai_ref_median,
            szalai_ref_scale=szalai_ref_scale,
        )

    return _provider
