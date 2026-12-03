"""Shared synthetic mini-index fixtures for PhenoCel S3A unit tests (Zero-GPU / Zero-Modal)."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import sparse

from phenocel.index import ContextIndex
from phenocel.schemas import CONTEXT_LINEAGE_MAP, ContextId

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_index_modal as bim  # noqa: E402
import build_null_distributions as bnd  # noqa: E402

SYNTHETIC_MODEL_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"


def build_synthetic_context_dir(
    ctx_dir: Path,
    *,
    context_id: ContextId,
    n_drugs: int | None = None,
    n_crispr: int | None = None,
    n_genes: int = 400,
    version: str = "v0.1",
    seed: int = 42,
) -> dict[str, Any]:
    """Create a schema-exact 5-file PhenoCel context directory in ``ctx_dir``.

    Uses ``scripts/build_index_modal.py:get_metadata_parquet_schema()`` and
    ``scripts/build_null_distributions.py:build_null_distributions_for_context()``
    for 1:1 artifact parity with production v0.1 indices.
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
    assert m >= 4, "Need at least 4 perturbations for synthetic context"
    assert n_genes >= 340, "Need at least 340 genes to exercise top_n=150 cleanly"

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
    unique_anchors: list[str] = list(dict.fromkeys(anchor_genes))
    extra = [f"GENE{i:04d}" for i in range(n_genes - len(unique_anchors))]
    gene_vocab = sorted(unique_anchors + extra)
    g = len(gene_vocab)
    gene_to_col = {gene: idx for idx, gene in enumerate(gene_vocab)}

    # Build Stage 1 sparse reciprocal-rank-like weights (enough +/- genes for N=150).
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

    # Plant a strong mimic pair (row 0 & row 1) and a strong reverser (row 2 = -row 0).
    stage1_dense[1] = stage1_dense[0] * np.float32(0.95)
    stage1_dense[2] = -stage1_dense[0] * np.float32(0.95)

    # Plant an explicitly pan-toxic drug at row (n_drugs - 1) triggering all 10 Szalai markers.
    tox_drug_row = n_drugs - 1
    stage1_dense[tox_drug_row, :] = np.float32(0.0)
    for gene in bnd.SZALAI_STRESS_UP:
        stage1_dense[tox_drug_row, gene_to_col[gene]] = np.float32(1.0)
    for gene in bnd.SZALAI_PROLIF_DOWN:
        stage1_dense[tox_drug_row, gene_to_col[gene]] = np.float32(-1.0)

    # In k562_aligned, make CRISPR row 0 (ABL1) strongly mimicked by drug row 0.
    if n_crispr > 0:
        crispr_abl1_row = n_drugs
        stage1_dense[crispr_abl1_row] = stage1_dense[0] * np.float32(0.92)

    stage1_csr = sparse.csr_matrix(stage1_dense)
    sparse.save_npz(ctx_dir / "stage1_ranks.npz", stage1_csr)

    # Build Stage 2 persisted float16 LFCs with planted mimic/reverser and a sparse zero-MAD row.
    stage2_f16 = rng.normal(loc=0.0, scale=0.45, size=(m, g)).astype(np.float16)
    stage2_f16[1] = (stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    stage2_f16[2] = (-stage2_f16[0].astype(np.float32) * 0.95).astype(np.float16)
    # Row 3: >75% exact zeros to exercise Stage 2 zero-MAD fallback path.
    sparse_lfc = np.zeros(g, dtype=np.float32)
    sparse_lfc[:25] = np.linspace(0.2, 1.4, 25, dtype=np.float32)
    sparse_lfc[25:50] = -np.linspace(0.2, 1.4, 25, dtype=np.float32)
    stage2_f16[3] = sparse_lfc.astype(np.float16)
    # Plant clean high-specificity target modulation for EGFR (row 4) and GPNMB (row 5).
    if n_drugs >= 6:
        stage2_f16[4, :] = np.float16(0.0)
        stage2_f16[4, gene_to_col["EGFR"]] = np.float16(-1.5)
        stage2_f16[4, gene_to_col["GENE0000"]] = np.float16(0.05)
        stage2_f16[5, :] = np.float16(0.0)
        stage2_f16[5, gene_to_col["GPNMB"]] = np.float16(1.6)
        stage2_f16[5, gene_to_col["GENE0001"]] = np.float16(-0.05)
    if n_crispr > 0:
        stage2_f16[n_drugs] = (stage2_f16[0].astype(np.float32) * 0.9).astype(np.float16)

    np.save(ctx_dir / "stage2_lfc.npy", stage2_f16)

    # Assemble exact 25-column metadata.parquet using build_index_modal.get_metadata_parquet_schema.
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
        rows_data["smiles_canonical"].append("CCO")
        rows_data["inchikey"].append(ikey)
        rows_data["concentration_um"].append(0.5)
        rows_data["gene_target"].append(None)
        moa_val = "Bcr-Abl kinase inhibitor" if i in (0, 1) else (
            "HDAC inhibitor" if i in (2, 3) else None
        )
        rows_data["moa"].append(moa_val)
        rows_data["moa_list"].append([moa_val] if moa_val is not None else [])
        rows_data["clinical_phase"].append(phase_cycle[i % len(phase_cycle)])
        tier = "core_clinical" if i < n_drugs - 1 else "benchmark_anchor"
        rows_data["inclusion_tier"].append(tier)
        rows_data["known_targets"].append(["ABL1", "BCR"] if i in (0, 1) else ["EGFR"])
        syns = [f"syn-unique-{i}"]
        if i in (0, 1):
            syns.append("shared-ambiguous-syn")
        rows_data["merged_synonyms"].append(syns)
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
    arrays = [pa.array(rows_data[field.name], type=field.type) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    pq.write_table(table, ctx_dir / "metadata.parquet", compression="zstd", store_schema=True)

    manifest = {
        "index_version": version,
        "context_id": context_id,
        "cell_lineage": CONTEXT_LINEAGE_MAP[context_id],
        "model_id": "google/cellgemma-e4b",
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


@pytest.fixture
def synthetic_indices_root(tmp_path: Path) -> Path:
    """Build synthetic ``tahoe_solid`` and ``k562_aligned`` mini-indices under ``tmp_path/v0.1``."""
    build_synthetic_context_dir(
        tmp_path / "v0.1" / "tahoe_solid",
        context_id="tahoe_solid",
        seed=101,
    )
    build_synthetic_context_dir(
        tmp_path / "v0.1" / "k562_aligned",
        context_id="k562_aligned",
        seed=202,
    )
    return tmp_path


@pytest.fixture
def mini_tahoe_dir(synthetic_indices_root: Path) -> Path:
    return synthetic_indices_root / "v0.1" / "tahoe_solid"


@pytest.fixture
def mini_k562_dir(synthetic_indices_root: Path) -> Path:
    return synthetic_indices_root / "v0.1" / "k562_aligned"


@pytest.fixture
def mini_tahoe_index(mini_tahoe_dir: Path) -> Iterator[ContextIndex]:
    idx = ContextIndex.from_dir(mini_tahoe_dir, expected_context_id="tahoe_solid")
    try:
        yield idx
    finally:
        idx.close()


@pytest.fixture
def mini_k562_index(mini_k562_dir: Path) -> Iterator[ContextIndex]:
    idx = ContextIndex.from_dir(mini_k562_dir, expected_context_id="k562_aligned")
    try:
        yield idx
    finally:
        idx.close()
