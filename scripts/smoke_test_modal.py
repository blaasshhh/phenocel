"""Modal smoke test and empirical calibration harness for PhenoCel Gates 1, 2, and 3.

Pure-CPU scientific, mathematical, and offline analysis helpers live in the top
portion of this module with ZERO unconditional imports of ``torch``,
``transformers``, or ``modal``. Imports from ``phenocel.*`` and
``huggingface_hub`` are kept lazy inside CPU functions so this module can also
be imported cleanly inside minimal remote Modal GPU containers.

Empirical Decision Gates covered:
- Gate 1: Serving engine fidelity (>99% valid ``+GENE``/``-GENE`` tokens) and
  throughput comparison for ``google/cellgemma-e4b`` (``Gemma4ForCausalLM``).
- Gate 2: ``k562_aligned`` branch (``tahoe_renorm`` @ 1543 UMI vs
  ``sciplex_renorm`` @ 1000 UMI) and concentration (``0.5 uM`` vs ``1.0 uM``)
  using 15 pilot drugs (3 positive controls + 12 distractors), unbiased 3-pair
  MRR, pooled Szalai viability/stress guardrail, and ``k562`` Stage 2 sign audit.
- Gate 3: Empirical ``max_new_tokens`` (``ceil(P99 * 1.25 / 256) * 256``) and
  both inclusive and disjoint out-of-sample ``n_repeats`` stability analysis.

Offline CPU analysis usage (zero GPU, zero Modal):
    uv run python scripts/smoke_test_modal.py --stage analyze --input-dir .cache/s1b
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Pinned Hugging Face model & empirical UMI / sampling constants
# ---------------------------------------------------------------------------

MODEL_ID: Final[str] = "google/cellgemma-e4b"
MODEL_REVISION: Final[str] = "6212145e0131d3744171739ea5232afc6aaa7c76"

TAHOE_TARGET_UMI: Final[float] = 1543.0
K562_NATIVE_UMI: Final[float] = 12142.0
# Empirically calibrated from decoders/sciplex/model.safetensors
# bn0.running_mean[12]=0.1482 vs tahoe=0.2198 and k562=0.7734.
SCIPLEX_TARGET_UMI: Final[float] = 1000.0

GATE1_SEED: Final[int] = 42
SAMPLING_TEMPERATURE: Final[float] = 0.7
SAMPLING_TOP_P: Final[float] = 0.95
SAMPLING_TOP_K: Final[int] = 64
PILOT_MAX_NEW_TOKENS: Final[int] = 8192

DEFAULT_LOCAL_CACHE_DIR: Final[Path] = Path(".cache/s1b")
DEFAULT_BENCHMARK_OUTPUT: Final[Path] = Path("benchmarks/s1b_gates_1_2_3.json")

# ---------------------------------------------------------------------------
# Verified Pilot Panel (PubChem + RDKit canonical isomeric SMILES & InChIKeys)
# ---------------------------------------------------------------------------

GATE1_CRISPR_GENES: Final[tuple[str, ...]] = ("ABL1", "BCR", "HDAC1", "MTOR", "MYC")
GATE2_CRISPR_GENES: Final[tuple[str, ...]] = ("ABL1", "BCR", "HDAC1", "MTOR")
GATE2_POSITIVE_PAIRS: Final[dict[str, str]] = {
    "ABL1": "Imatinib",
    "BCR": "Imatinib",
    "HDAC1": "Vorinostat",
    "MTOR": "Everolimus",
}
GATE1_TAHOE_DRUGS: Final[tuple[str, ...]] = (
    "Imatinib",
    "Vorinostat",
    "Everolimus",
    "Erlotinib",
    "Trametinib",
)


@dataclass(frozen=True)
class PilotDrug:
    """Verified small-molecule entry for the S1B empirical pilot panel."""

    name: str
    role: Literal["positive", "distractor"]
    target_genes: tuple[str, ...]
    moa: str
    smiles: str
    inchikey: str


PILOT_DRUGS: Final[tuple[PilotDrug, ...]] = (
    PilotDrug(
        name="Imatinib",
        role="positive",
        target_genes=("ABL1", "BCR"),
        moa="BCR-ABL1 inhibitor",
        smiles="Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        inchikey="KTUFNOKKBVMGRW-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Vorinostat",
        role="positive",
        target_genes=("HDAC1",),
        moa="HDAC inhibitor",
        smiles="O=C(CCCCCCC(=O)Nc1ccccc1)NO",
        inchikey="WAEXFXRVDQXREF-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Everolimus",
        role="positive",
        target_genes=("MTOR",),
        moa="mTORC1 inhibitor",
        smiles=(
            "CO[C@H]1C[C@@H]2CC[C@@H](C)[C@@](O)(O2)C(=O)C(=O)N2CCCC[C@H]2C(=O)"
            "O[C@H]([C@H](C)C[C@@H]2CC[C@@H](OCCO)[C@H](OC)C2)CC(=O)[C@H](C)"
            "/C=C(\\C)[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)/C=C/C=C/C=C/1C"
        ),
        inchikey="HKVAMNSJSFKALM-GKUWKFKPSA-N",
    ),
    PilotDrug(
        name="Erlotinib",
        role="distractor",
        target_genes=(),
        moa="EGFR inhibitor (lineage negative in K562)",
        smiles="C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
        inchikey="AAKJLRGGTJKAMG-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Vemurafenib",
        role="distractor",
        target_genes=(),
        moa="BRAF inhibitor",
        smiles="CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F",
        inchikey="GPXBXXGIAQBQNI-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Trametinib",
        role="distractor",
        target_genes=(),
        moa="MEK1/2 inhibitor",
        smiles="CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
        inchikey="LIRYPHYGHXZJBZ-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Palbociclib",
        role="distractor",
        target_genes=(),
        moa="CDK4/6 inhibitor",
        smiles="CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O",
        inchikey="AHJRHEGDXFFMBM-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Ruxolitinib",
        role="distractor",
        target_genes=(),
        moa="JAK1/2 inhibitor",
        smiles="N#CC[C@H](C1CCCC1)n1cc(-c2ncnc3[nH]ccc23)cn1",
        inchikey="HFNKQEVNSGCOJV-OAHLLOKOSA-N",
    ),
    PilotDrug(
        name="Dexamethasone",
        role="distractor",
        target_genes=(),
        moa="Glucocorticoid receptor agonist",
        smiles=(
            "C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@]4(C)[C@@]3(F)"
            "[C@@H](O)C[C@]2(C)[C@@]1(O)C(=O)CO"
        ),
        inchikey="UREBDLICKHMUKA-CXSFZGCWSA-N",
    ),
    PilotDrug(
        name="Metformin",
        role="distractor",
        target_genes=(),
        moa="AMPK activator / biguanide",
        smiles="CN(C)C(=N)N=C(N)N",
        inchikey="XZWYZXLIPXDOLR-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Atorvastatin",
        role="distractor",
        target_genes=(),
        moa="HMG-CoA reductase inhibitor",
        smiles=(
            "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1"
            "CC[C@@H](O)C[C@@H](O)CC(=O)O"
        ),
        inchikey="XUKUURHRXDUEBC-KAYWLYCHSA-N",
    ),
    PilotDrug(
        name="Celecoxib",
        role="distractor",
        target_genes=(),
        moa="COX-2 inhibitor",
        smiles="Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
        inchikey="RZEKVGVHFLEQIL-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Tamoxifen",
        role="distractor",
        target_genes=(),
        moa="SERM / estrogen receptor modulator",
        smiles="CC/C(=C(\\c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
        inchikey="NKANXQFJJICGDU-QPLCGJKRSA-N",
    ),
    PilotDrug(
        name="Ciprofloxacin",
        role="distractor",
        target_genes=(),
        moa="Bacterial DNA gyrase inhibitor",
        smiles="O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O",
        inchikey="MYSWGUAQZAJSOK-UHFFFAOYSA-N",
    ),
    PilotDrug(
        name="Losartan",
        role="distractor",
        target_genes=(),
        moa="Angiotensin II AT1 antagonist",
        smiles="CCCCc1nc(Cl)c(CO)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1",
        inchikey="PSIFNNKUMBGKDQ-UHFFFAOYSA-N",
    ),
)

PILOT_DRUGS_BY_NAME: Final[dict[str, PilotDrug]] = {drug.name: drug for drug in PILOT_DRUGS}

# Szalai et al. (NAR, 2019) conserved viability/stress vs proliferation markers.
SZALAI_STRESS_UP: Final[tuple[str, ...]] = (
    "DDIT3",
    "ATF3",
    "ATF4",
    "CDKN1A",
    "GADD45A",
    "HSPA1A",
)
SZALAI_PROLIF_DOWN: Final[tuple[str, ...]] = ("MKI67", "TOP2A", "CDK1", "BIRC5")

_SIGNED_GENE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[+-][A-Z0-9][A-Z0-9._-]*$")


# ---------------------------------------------------------------------------
# UMI renormalization and Source: ordinal invariance verification
# ---------------------------------------------------------------------------


def _extract_cell_expression(
    dataset_entry: Mapping[str, Any],
    cell_idx: int,
) -> NDArray[np.float32]:
    """Extract a 1D float32 expression vector from a ``controls_sample.json`` entry."""
    cells = dataset_entry["cells"]
    cell = cells[cell_idx]
    raw_expr = cell["expression"] if isinstance(cell, Mapping) else cell
    expr = np.asarray(raw_expr, dtype=np.float32)
    n_genes = len(dataset_entry["genes"])
    if expr.ndim != 1 or expr.shape[0] != n_genes:
        raise ValueError(
            f"Cell {cell_idx} expression length ({expr.shape}) does not match "
            f"gene list length ({n_genes})"
        )
    return expr


def renormalize_expression_to_umi(
    src_expr: NDArray[Any] | Sequence[float],
    src_genes: Sequence[str],
    dst_genes: Sequence[str],
    target_umi: float,
) -> NDArray[np.float32]:
    """Project a log1p expression profile onto ``dst_genes`` and rescale UMI sum.

    Implements the exact lineage-preserving transformation from
    ``SCIENTIFIC_METHODOLOGY.md`` Section 2.1:

    1. Restrict ``src_expr`` to ``common = src_genes ∩ dst_genes``.
    2. Invert ``log1p`` in ``float64``: ``u = expm1(src_expr[common])``.
    3. Rescale ``u_scaled = u * (target_umi / u.sum())``.
    4. Write ``log1p(u_scaled).astype(np.float32)`` into ``dst_genes`` slots
       and ``0.0`` into ``dst_genes \\ common``.
    """
    if isinstance(target_umi, bool) or not math.isfinite(target_umi) or target_umi <= 0.0:
        raise ValueError(f"target_umi must be finite and strictly positive (got {target_umi!r})")

    src = np.asarray(src_expr, dtype=np.float64)
    if src.ndim != 1:
        raise ValueError(f"src_expr must be 1D (got shape {src.shape})")
    if src.shape[0] != len(src_genes):
        raise ValueError(
            f"src_expr length ({src.shape[0]}) must match src_genes length ({len(src_genes)})"
        )
    if not np.all(np.isfinite(src)):
        raise ValueError("src_expr must contain only finite values")
    if np.any(src < 0.0):
        raise ValueError("src_expr must be non-negative (log1p UMI scale)")
    if len(dst_genes) == 0:
        raise ValueError("dst_genes must be non-empty")

    dst_index: dict[str, int] = {gene.upper(): idx for idx, gene in enumerate(dst_genes)}
    shared_src: list[int] = []
    shared_dst: list[int] = []
    for s_idx, gene in enumerate(src_genes):
        d_idx = dst_index.get(gene.upper())
        if d_idx is not None:
            shared_src.append(s_idx)
            shared_dst.append(d_idx)

    if not shared_src:
        raise ValueError("src_genes and dst_genes share zero overlapping genes")

    umi = np.expm1(src[shared_src])
    umi_sum = float(umi.sum())
    if not math.isfinite(umi_sum) or umi_sum <= 0.0:
        raise ValueError(f"Shared-gene UMI sum must be finite and positive (got {umi_sum!r})")

    umi_scaled = umi * (float(target_umi) / umi_sum)
    out = np.zeros(len(dst_genes), dtype=np.float32)
    out[shared_dst] = np.log1p(umi_scaled).astype(np.float32)

    if not np.all(np.isfinite(out)) or np.any(out < np.float32(0.0)):
        raise ValueError("Renormalized expression contains non-finite or negative values")
    return out


def verify_source_ordinal_invariance(
    src_expr: NDArray[Any] | Sequence[float],
    src_genes: Sequence[str],
    renorm_expr: NDArray[Any] | Sequence[float],
    dst_genes: Sequence[str],
    top_k: int = 1000,
) -> bool:
    """Verify that UMI renormalization preserves ``Source:`` top-k rank order.

    Because real single-cell UMI vectors contain exact ties (identical integer
    UMI counts) and ``src_genes`` / ``dst_genes`` use different column orders,
    this check verifies BOTH:

    1. Exact ``format_top_genes`` string equality when ``src_expr`` is projected
       onto ``dst_genes`` (preserving ``dst_genes`` tie-break order).
    2. Exact value-rank profile equality against ``src_expr`` restricted to
       ``src_genes ∩ dst_genes`` (guaranteeing zero rank inversions, zero
       ``float32`` tie collisions, and zero non-shared genes entering top-k).
    """
    from phenocel.inference.prompt_builder import format_top_genes

    src = np.asarray(src_expr, dtype=np.float64)
    renorm = np.asarray(renorm_expr, dtype=np.float32)
    if src.ndim != 1 or src.shape[0] != len(src_genes):
        raise ValueError("src_expr length must match src_genes")
    if renorm.ndim != 1 or renorm.shape[0] != len(dst_genes):
        raise ValueError("renorm_expr length must match dst_genes")

    dst_index: dict[str, int] = {gene.upper(): idx for idx, gene in enumerate(dst_genes)}
    src_in_dst = np.zeros(len(dst_genes), dtype=np.float32)
    shared_lookup: dict[str, float] = {}
    shared_src_vals: list[float] = []

    for s_idx, gene in enumerate(src_genes):
        g_upper = gene.upper()
        d_idx = dst_index.get(g_upper)
        if d_idx is not None:
            val = float(src[s_idx])
            src_in_dst[d_idx] = np.float32(val)
            shared_lookup[g_upper] = val
            if val > 0.0:
                shared_src_vals.append(val)

    top_src_dst = format_top_genes(src_in_dst, dst_genes, k=top_k).split()
    top_renorm = format_top_genes(renorm, dst_genes, k=top_k).split()
    if top_src_dst != top_renorm:
        return False

    # Every emitted gene must belong to the shared vocabulary and reproduce the
    # exact descending sorted positive source expression values.
    if any(gene not in shared_lookup for gene in top_renorm):
        return False
    expected_vals = sorted(shared_src_vals, reverse=True)[:top_k]
    observed_vals = [shared_lookup[gene] for gene in top_renorm]
    return observed_vals == expected_vals


# ---------------------------------------------------------------------------
# Deterministic Gate 1 and Gate 2/3 prompt manifest builders
# ---------------------------------------------------------------------------


def build_gate1_tasks(
    controls_all: Mapping[str, Any],
    kg_sentences: Mapping[str, str],
    decoders_mean_deltas: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Build the 10 real Gate 1 serving-fidelity prompts (5 tahoe + 5 k562)."""
    from phenocel.inference.prompt_builder import PromptBuilder, compute_mean_shift_baseline
    from phenocel.schemas import PerturbationSpec

    builder = PromptBuilder(kg_sentences=kg_sentences)
    tasks: list[dict[str, Any]] = []

    tahoe_entry = controls_all["tahoe"]
    tahoe_genes: list[str] = list(tahoe_entry["genes"])
    tahoe_mean_delta = decoders_mean_deltas["tahoe"]

    for cell_idx, drug_name in enumerate(GATE1_TAHOE_DRUGS):
        drug = PILOT_DRUGS_BY_NAME[drug_name]
        ctrl_expr = _extract_cell_expression(tahoe_entry, cell_idx)
        baseline = compute_mean_shift_baseline(ctrl_expr, tahoe_genes, tahoe_mean_delta)
        spec = PerturbationSpec(
            modality="small_molecule",
            context_id="tahoe_solid",
            decoder_name="tahoe",
            drug_name=drug.name,
            smiles=drug.smiles,
            concentration_um=0.5,
        )
        turn_prompt, prompt_sha256 = builder.build_with_hash(spec, tahoe_genes, ctrl_expr, baseline)
        tasks.append(
            {
                "task_id": f"gate1__tahoe_native__{drug.name}__0.5uM__cell{cell_idx}",
                "group": "gate1",
                "tags": ["gate1"],
                "branch": "tahoe_native",
                "context_id": "tahoe_solid",
                "decoder_name": "tahoe",
                "perturbation_name": drug.name,
                "modality": "small_molecule",
                "concentration_um": 0.5,
                "cell_idx": cell_idx,
                "seed": GATE1_SEED,
                "max_new_tokens": PILOT_MAX_NEW_TOKENS,
                "turn_prompt": turn_prompt,
                "prompt_sha256": prompt_sha256,
            }
        )

    k562_entry = controls_all["k562"]
    k562_genes: list[str] = list(k562_entry["genes"])
    k562_mean_delta = decoders_mean_deltas["k562"]

    for cell_idx, gene in enumerate(GATE1_CRISPR_GENES):
        ctrl_expr = _extract_cell_expression(k562_entry, cell_idx)
        baseline = compute_mean_shift_baseline(ctrl_expr, k562_genes, k562_mean_delta)
        spec = PerturbationSpec(
            modality="crispr_knockdown",
            context_id="k562_aligned",
            decoder_name="k562",
            gene_symbol=gene,
        )
        turn_prompt, prompt_sha256 = builder.build_with_hash(spec, k562_genes, ctrl_expr, baseline)
        tasks.append(
            {
                "task_id": f"gate1__k562_crispr__{gene}__cell{cell_idx}",
                "group": "gate1",
                "tags": ["gate1"],
                "branch": "k562_crispr",
                "context_id": "k562_aligned",
                "decoder_name": "k562",
                "perturbation_name": gene,
                "modality": "crispr_knockdown",
                "concentration_um": None,
                "cell_idx": cell_idx,
                "seed": GATE1_SEED,
                "max_new_tokens": PILOT_MAX_NEW_TOKENS,
                "turn_prompt": turn_prompt,
                "prompt_sha256": prompt_sha256,
            }
        )

    return tasks


def build_gate2_3_tasks(
    controls_all: Mapping[str, Any],
    kg_sentences: Mapping[str, str],
    decoders_mean_deltas: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Build the deduplicated 240-task Gate 2 + Gate 3 prompt manifest.

    Breakdown (240 unique tasks total):
    - Gate 2 drugs (180): 15 drugs x 2 branches (``tahoe_renorm`` [1543 UMI],
      ``sciplex_renorm`` [1000 UMI]) x 2 concentrations (``0.5``, ``1.0`` uM)
      x 3 K562 cells (``0, 1, 2``).
    - Gate 2 CRISPRi (12): 4 genes (``ABL1``, ``BCR``, ``HDAC1``, ``MTOR``)
      x 3 K562 cells (``0, 1, 2``).
    - Gate 3 variance extras (48):
      * ``cell_idx 3..9`` for ``Imatinib`` & ``Vorinostat`` in
        ``tahoe_renorm @ 0.5 uM`` (14 tasks)
      * ``cell_idx 3..9`` for ``ABL1`` & ``HDAC1`` in ``k562_crispr`` (14 tasks)
      * ``cell_idx 0..9`` for ``Imatinib`` & ``Erlotinib`` in
        ``tahoe_native @ 0.5 uM`` (20 tasks)
    """
    from phenocel.inference.prompt_builder import PromptBuilder, compute_mean_shift_baseline
    from phenocel.schemas import PerturbationSpec

    builder = PromptBuilder(kg_sentences=kg_sentences)

    tahoe_entry = controls_all["tahoe"]
    k562_entry = controls_all["k562"]
    tahoe_genes: list[str] = list(tahoe_entry["genes"])
    k562_genes: list[str] = list(k562_entry["genes"])
    sciplex_genes: list[str] = list(decoders_mean_deltas["sciplex"].keys())

    tahoe_mean_delta = decoders_mean_deltas["tahoe"]
    sciplex_mean_delta = decoders_mean_deltas["sciplex"]
    k562_mean_delta = decoders_mean_deltas["k562"]

    # Precompute control & baseline vectors for cells 0..9 cleanly and verify
    # ordinal invariance for every renormalized K562 control cell.
    k562_ctrl_by_cell: dict[int, NDArray[np.float32]] = {}
    k562_base_by_cell: dict[int, NDArray[np.float32]] = {}
    tahoe_renorm_by_cell: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    sciplex_renorm_by_cell: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}
    tahoe_native_by_cell: dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] = {}

    for cell_idx in range(10):
        k_ctrl = _extract_cell_expression(k562_entry, cell_idx)
        k562_ctrl_by_cell[cell_idx] = k_ctrl
        k562_base_by_cell[cell_idx] = compute_mean_shift_baseline(
            k_ctrl, k562_genes, k562_mean_delta
        )

        t_renorm = renormalize_expression_to_umi(k_ctrl, k562_genes, tahoe_genes, TAHOE_TARGET_UMI)
        if not verify_source_ordinal_invariance(k_ctrl, k562_genes, t_renorm, tahoe_genes):
            raise RuntimeError(
                f"Source ordinal invariance failed for k562->tahoe cell_idx={cell_idx}"
            )
        tahoe_renorm_by_cell[cell_idx] = (
            t_renorm,
            compute_mean_shift_baseline(t_renorm, tahoe_genes, tahoe_mean_delta),
        )

        if cell_idx < 3:
            s_renorm = renormalize_expression_to_umi(
                k_ctrl, k562_genes, sciplex_genes, SCIPLEX_TARGET_UMI
            )
            if not verify_source_ordinal_invariance(k_ctrl, k562_genes, s_renorm, sciplex_genes):
                raise RuntimeError(
                    f"Source ordinal invariance failed for k562->sciplex cell_idx={cell_idx}"
                )
            sciplex_renorm_by_cell[cell_idx] = (
                s_renorm,
                compute_mean_shift_baseline(s_renorm, sciplex_genes, sciplex_mean_delta),
            )

        t_ctrl = _extract_cell_expression(tahoe_entry, cell_idx)
        tahoe_native_by_cell[cell_idx] = (
            t_ctrl,
            compute_mean_shift_baseline(t_ctrl, tahoe_genes, tahoe_mean_delta),
        )

    tasks: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()

    def _append_task(task: dict[str, Any]) -> None:
        tid = str(task["task_id"])
        if tid in seen_task_ids:
            raise ValueError(f"Duplicate task_id detected in Gate 2/3 manifest: {tid}")
        seen_task_ids.add(tid)
        tasks.append(task)

    def _make_drug_task(
        *,
        branch: str,
        context_id: Literal["tahoe_solid", "k562_aligned"],
        decoder_name: Literal["tahoe", "sciplex"],
        genes: Sequence[str],
        ctrl_expr: NDArray[np.float32],
        baseline: NDArray[np.float32],
        drug: PilotDrug,
        concentration_um: float,
        cell_idx: int,
        tags: list[str],
    ) -> dict[str, Any]:
        spec = PerturbationSpec(
            modality="small_molecule",
            context_id=context_id,
            decoder_name=decoder_name,
            drug_name=drug.name,
            smiles=drug.smiles,
            concentration_um=concentration_um,
        )
        turn_prompt, prompt_sha256 = builder.build_with_hash(spec, genes, ctrl_expr, baseline)
        conc_label = f"{concentration_um:g}uM"
        return {
            "task_id": f"{branch}__{drug.name}__{conc_label}__cell{cell_idx}",
            "group": "gate2_3",
            "tags": tags,
            "branch": branch,
            "context_id": context_id,
            "decoder_name": decoder_name,
            "perturbation_name": drug.name,
            "modality": "small_molecule",
            "concentration_um": concentration_um,
            "cell_idx": cell_idx,
            "seed": 1000 + cell_idx,
            "max_new_tokens": PILOT_MAX_NEW_TOKENS,
            "turn_prompt": turn_prompt,
            "prompt_sha256": prompt_sha256,
        }

    def _make_crispr_task(
        *,
        gene: str,
        cell_idx: int,
        tags: list[str],
    ) -> dict[str, Any]:
        spec = PerturbationSpec(
            modality="crispr_knockdown",
            context_id="k562_aligned",
            decoder_name="k562",
            gene_symbol=gene,
        )
        turn_prompt, prompt_sha256 = builder.build_with_hash(
            spec, k562_genes, k562_ctrl_by_cell[cell_idx], k562_base_by_cell[cell_idx]
        )
        return {
            "task_id": f"k562_crispr__{gene}__cell{cell_idx}",
            "group": "gate2_3",
            "tags": tags,
            "branch": "k562_crispr",
            "context_id": "k562_aligned",
            "decoder_name": "k562",
            "perturbation_name": gene,
            "modality": "crispr_knockdown",
            "concentration_um": None,
            "cell_idx": cell_idx,
            "seed": 1000 + cell_idx,
            "max_new_tokens": PILOT_MAX_NEW_TOKENS,
            "turn_prompt": turn_prompt,
            "prompt_sha256": prompt_sha256,
        }

    # 1. Gate 2 drugs: 15 drugs x 2 branches x 2 concentrations x 3 cells = 180 tasks.
    branch_specs: list[
        tuple[
            str,
            Literal["tahoe", "sciplex"],
            Sequence[str],
            dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]],
        ]
    ] = [
        ("tahoe_renorm", "tahoe", tahoe_genes, tahoe_renorm_by_cell),
        ("sciplex_renorm", "sciplex", sciplex_genes, sciplex_renorm_by_cell),
    ]
    for branch, decoder_name, branch_genes, cell_map in branch_specs:
        for conc in (0.5, 1.0):
            for drug in PILOT_DRUGS:
                for cell_idx in range(3):
                    is_shared_gate3 = (
                        branch == "tahoe_renorm"
                        and conc == 0.5
                        and drug.name in ("Imatinib", "Vorinostat")
                    )
                    tags = ["gate2", "gate3"] if is_shared_gate3 else ["gate2"]
                    ctrl_expr, baseline = cell_map[cell_idx]
                    _append_task(
                        _make_drug_task(
                            branch=branch,
                            context_id="k562_aligned",
                            decoder_name=decoder_name,
                            genes=branch_genes,
                            ctrl_expr=ctrl_expr,
                            baseline=baseline,
                            drug=drug,
                            concentration_um=conc,
                            cell_idx=cell_idx,
                            tags=tags,
                        )
                    )

    # 2. Gate 2 CRISPRi: 4 genes x 3 cells = 12 tasks.
    for gene in GATE2_CRISPR_GENES:
        for cell_idx in range(3):
            tags = ["gate2", "gate3"] if gene in ("ABL1", "HDAC1") else ["gate2"]
            _append_task(_make_crispr_task(gene=gene, cell_idx=cell_idx, tags=tags))

    # 3a. Gate 3 extras: cell_idx 3..9 for Imatinib & Vorinostat in tahoe_renorm @ 0.5 uM (14).
    for drug_name in ("Imatinib", "Vorinostat"):
        drug = PILOT_DRUGS_BY_NAME[drug_name]
        for cell_idx in range(3, 10):
            ctrl_expr, baseline = tahoe_renorm_by_cell[cell_idx]
            _append_task(
                _make_drug_task(
                    branch="tahoe_renorm",
                    context_id="k562_aligned",
                    decoder_name="tahoe",
                    genes=tahoe_genes,
                    ctrl_expr=ctrl_expr,
                    baseline=baseline,
                    drug=drug,
                    concentration_um=0.5,
                    cell_idx=cell_idx,
                    tags=["gate3"],
                )
            )

    # 3b. Gate 3 extras: cell_idx 3..9 for ABL1 & HDAC1 in k562_crispr (14).
    for gene in ("ABL1", "HDAC1"):
        for cell_idx in range(3, 10):
            _append_task(_make_crispr_task(gene=gene, cell_idx=cell_idx, tags=["gate3"]))

    # 3c. Gate 3 extras: cell_idx 0..9 for Imatinib & Erlotinib in tahoe_native @ 0.5 uM (20).
    for drug_name in ("Imatinib", "Erlotinib"):
        drug = PILOT_DRUGS_BY_NAME[drug_name]
        for cell_idx in range(10):
            ctrl_expr, baseline = tahoe_native_by_cell[cell_idx]
            _append_task(
                _make_drug_task(
                    branch="tahoe_native",
                    context_id="tahoe_solid",
                    decoder_name="tahoe",
                    genes=tahoe_genes,
                    ctrl_expr=ctrl_expr,
                    baseline=baseline,
                    drug=drug,
                    concentration_um=0.5,
                    cell_idx=cell_idx,
                    tags=["gate3"],
                )
            )

    return tasks


# ---------------------------------------------------------------------------
# Gate 1: Stage 1 token validity and serving engine fidelity filter
# ---------------------------------------------------------------------------


def evaluate_stage1_token_validity(
    raw_text: str,
    valid_gene_vocab: AbstractSet[str] | Mapping[str, Any],
) -> dict[str, Any]:
    """Measure Stage 1 syntax validity, gene-vocabulary validity, and sign balance."""
    vocab_upper = {gene.upper() for gene in valid_gene_vocab}
    tokens = raw_text.split()
    n_tokens = len(tokens)

    n_syntax_valid = 0
    n_vocab_valid = 0
    n_up = 0
    n_down = 0
    malformed_examples: list[str] = []

    for token in tokens:
        syntax_ok = bool(_SIGNED_GENE_TOKEN_RE.match(token))
        if syntax_ok:
            n_syntax_valid += 1
            gene = token[1:]
            if gene in vocab_upper:
                n_vocab_valid += 1
                if token[0] == "+":
                    n_up += 1
                else:
                    n_down += 1
            elif len(malformed_examples) < 10:
                malformed_examples.append(token)
        elif len(malformed_examples) < 10:
            malformed_examples.append(token)

    is_empty = n_tokens == 0
    syntax_valid_rate = (n_syntax_valid / n_tokens) if n_tokens > 0 else 0.0
    vocab_valid_rate = (n_vocab_valid / n_tokens) if n_tokens > 0 else 0.0
    n_signed = n_up + n_down
    up_fraction = (n_up / n_signed) if n_signed > 0 else 0.0

    return {
        "n_tokens": n_tokens,
        "n_syntax_valid": n_syntax_valid,
        "n_vocab_valid": n_vocab_valid,
        "n_up": n_up,
        "n_down": n_down,
        "up_fraction": float(up_fraction),
        "syntax_valid_rate": float(syntax_valid_rate),
        "vocab_valid_rate": float(vocab_valid_rate),
        "is_empty": is_empty,
        "malformed_examples": malformed_examples,
    }


def evaluate_gate1_engine(
    engine_name: str,
    records: Sequence[Mapping[str, Any]],
    valid_gene_vocab: AbstractSet[str] | Mapping[str, Any],
    *,
    wall_time_sec: float | None = None,
    reference_summary: Mapping[str, Any] | None = None,
    min_valid_rate: float = 0.99,
) -> dict[str, Any]:
    """Evaluate one serving engine against the Gate 1 hard fidelity & throughput criteria."""
    if not records:
        return {
            "engine": engine_name,
            "n_prompts": 0,
            "n_errors": 0,
            "n_empty": 0,
            "total_tokens": 0,
            "syntax_valid_rate": 0.0,
            "vocab_valid_rate": 0.0,
            "mean_tokens_per_prompt": 0.0,
            "mean_up_fraction": 0.0,
            "wall_time_sec": wall_time_sec,
            "throughput_tokens_per_sec": 0.0,
            "perturbations_per_min": 0.0,
            "passes_fidelity_filter": False,
            "coherence_vs_reference": None,
            "per_prompt": [],
        }

    total_tokens = 0
    total_syntax_valid = 0
    total_vocab_valid = 0
    total_generated_tokens = 0
    n_empty = 0
    n_errors = 0
    up_fractions: list[float] = []
    per_prompt: list[dict[str, Any]] = []

    for rec in records:
        err = rec.get("error")
        if err:
            n_errors += 1
        raw_text = str(rec.get("raw_text") or "")
        metrics = evaluate_stage1_token_validity(raw_text, valid_gene_vocab)
        total_tokens += int(metrics["n_tokens"])
        total_syntax_valid += int(metrics["n_syntax_valid"])
        total_vocab_valid += int(metrics["n_vocab_valid"])
        total_generated_tokens += int(rec.get("n_generated_tokens") or metrics["n_tokens"])
        if metrics["is_empty"]:
            n_empty += 1
        if metrics["n_vocab_valid"] > 0:
            up_fractions.append(float(metrics["up_fraction"]))
        per_prompt.append(
            {
                "task_id": rec.get("task_id"),
                "n_generated_tokens": rec.get("n_generated_tokens"),
                "error": err,
                **metrics,
            }
        )

    n_prompts = len(records)
    syntax_rate = (total_syntax_valid / total_tokens) if total_tokens > 0 else 0.0
    vocab_rate = (total_vocab_valid / total_tokens) if total_tokens > 0 else 0.0
    mean_tokens = total_tokens / n_prompts
    mean_up_frac = float(np.mean(up_fractions)) if up_fractions else 0.0

    if wall_time_sec is None:
        latencies = [float(r["latency_sec"]) for r in records if r.get("latency_sec") is not None]
        effective_wall = float(sum(latencies)) if latencies else 0.0
    else:
        effective_wall = float(wall_time_sec)

    tok_per_sec = (total_generated_tokens / effective_wall) if effective_wall > 0.0 else 0.0
    perts_per_min = (n_prompts / effective_wall * 60.0) if effective_wall > 0.0 else 0.0

    coherence_vs_ref: dict[str, Any] | None = None
    coherence_ok = True
    if reference_summary is not None:
        ref_len = float(reference_summary.get("mean_tokens_per_prompt") or 0.0)
        ref_up = float(reference_summary.get("mean_up_fraction") or 0.0)
        length_ratio = (mean_tokens / ref_len) if ref_len > 0.0 else 0.0
        up_abs_diff = abs(mean_up_frac - ref_up)
        # Generous non-collapse bounds: length within 0.5x..2.0x and sign ratio within +/-0.20.
        coherence_ok = (0.5 <= length_ratio <= 2.0) and (up_abs_diff <= 0.20)
        coherence_vs_ref = {
            "length_ratio_vs_reference": float(length_ratio),
            "up_fraction_abs_diff_vs_reference": float(up_abs_diff),
            "is_coherent": coherence_ok,
        }

    passes_fidelity = (
        n_errors == 0
        and n_empty == 0
        and syntax_rate > min_valid_rate
        and vocab_rate > min_valid_rate
        and coherence_ok
    )

    return {
        "engine": engine_name,
        "n_prompts": n_prompts,
        "n_errors": n_errors,
        "n_empty": n_empty,
        "total_tokens": total_tokens,
        "syntax_valid_rate": float(syntax_rate),
        "vocab_valid_rate": float(vocab_rate),
        "mean_tokens_per_prompt": float(mean_tokens),
        "mean_up_fraction": float(mean_up_frac),
        "wall_time_sec": float(effective_wall),
        "throughput_tokens_per_sec": float(tok_per_sec),
        "perturbations_per_min": float(perts_per_min),
        "passes_fidelity_filter": bool(passes_fidelity),
        "coherence_vs_reference": coherence_vs_ref,
        "per_prompt": per_prompt,
    }


def select_gate1_winner(engine_summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Select the fastest serving engine that passes the Gate 1 hard fidelity filter."""
    passing = [
        summary
        for summary in engine_summaries.values()
        if bool(summary.get("passes_fidelity_filter"))
    ]
    if not passing:
        return {
            "winner_engine": None,
            "passing_engines": [],
            "rationale": "No serving engine passed the Gate 1 >99% fidelity filter.",
        }

    ranked = sorted(
        passing,
        key=lambda s: (
            -float(s.get("perturbations_per_min", 0.0)),
            -float(s.get("throughput_tokens_per_sec", 0.0)),
            str(s.get("engine", "")),
        ),
    )
    winner = ranked[0]
    return {
        "winner_engine": str(winner["engine"]),
        "passing_engines": [str(s["engine"]) for s in ranked],
        "winner_perturbations_per_min": float(winner.get("perturbations_per_min", 0.0)),
        "winner_throughput_tokens_per_sec": float(winner.get("throughput_tokens_per_sec", 0.0)),
        "rationale": (
            f"Selected {winner['engine']!r}: passed >99% syntax & vocab fidelity filter "
            f"with highest throughput ({winner.get('perturbations_per_min', 0.0):.2f} "
            f"perturbations/min, {winner.get('throughput_tokens_per_sec', 0.0):.1f} tok/s)."
        ),
    }


# ---------------------------------------------------------------------------
# Stage 1 consensus vectors, XSum, XCos, and robust Z-scoring
# ---------------------------------------------------------------------------


def stage1_to_weighted_vector(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
) -> dict[str, float]:
    """Convert ranked Stage 1 ``up`` / ``down`` lists into signed log-reciprocal weights.

    Exact formula from ``SCIENTIFIC_METHODOLOGY.md`` Section 2.2:
    ``w_{g,m} = s_{g,m} / log2(r_{g,m} + 1)`` for 1-indexed rank ``r >= 1``
    (``r=1 -> +-1.0``, ``r=3 -> +-0.5``). Duplicate occurrences within the same
    polarity retain their first (highest-magnitude) rank.
    """
    weights: dict[str, float] = {}

    seen_up: set[str] = set()
    for rank, raw_gene in enumerate(up_genes, start=1):
        gene = raw_gene.upper()
        if gene in seen_up:
            continue
        seen_up.add(gene)
        weights[gene] = weights.get(gene, 0.0) + (1.0 / math.log2(rank + 1))

    seen_down: set[str] = set()
    for rank, raw_gene in enumerate(down_genes, start=1):
        gene = raw_gene.upper()
        if gene in seen_down:
            continue
        seen_down.add(gene)
        weights[gene] = weights.get(gene, 0.0) - (1.0 / math.log2(rank + 1))

    return {g: w for g, w in weights.items() if w != 0.0}


def aggregate_stage1_consensus(
    replicate_lists: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> tuple[dict[str, float], dict[str, float]]:
    """Aggregate ``N`` stochastic Stage 1 replicates into ``(w_bar, pi)``.

    Returns:
        - ``w_bar``: mean signed reciprocal-rank weight per gene (exact zeros
          omitted to prevent sign ambiguity).
        - ``pi``: directional stability ``|sum_m s_{g,m}| / N`` in ``[0, 1]``.
    """
    n_reps = len(replicate_lists)
    if n_reps == 0:
        return {}, {}

    w_sum: dict[str, float] = {}
    sign_sum: dict[str, float] = {}
    for up_genes, down_genes in replicate_lists:
        rep_vec = stage1_to_weighted_vector(up_genes, down_genes)
        for gene, weight in rep_vec.items():
            w_sum[gene] = w_sum.get(gene, 0.0) + weight
            sign_sum[gene] = sign_sum.get(gene, 0.0) + (1.0 if weight > 0.0 else -1.0)

    w_bar = {gene: val / n_reps for gene, val in w_sum.items() if val != 0.0}
    pi = {gene: abs(sign_sum[gene]) / n_reps for gene in w_sum}
    return w_bar, pi


def consensus_to_ranked_signed_tokens(
    w_bar: Mapping[str, float],
    top_k: int | None = None,
) -> list[str]:
    """Emit ranked ``+GENE`` / ``-GENE`` tokens ordered by descending ``|w_bar[g]|``."""
    items = [
        (gene.upper(), float(weight))
        for gene, weight in w_bar.items()
        if weight != 0.0 and math.isfinite(weight)
    ]
    items.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    if top_k is not None:
        items = items[: max(0, top_k)]
    return [f"+{gene}" if weight > 0.0 else f"-{gene}" for gene, weight in items]


def _select_extreme_sets(
    query_vec: Mapping[str, float],
    top_n: int,
) -> tuple[list[str], list[str]]:
    """Select Top-N strictly positive (U_q) and Top-N strictly negative (D_q) genes."""
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1 (got {top_n})")

    pos = [
        (gene.upper(), float(val))
        for gene, val in query_vec.items()
        if math.isfinite(val) and val > 0.0
    ]
    neg = [
        (gene.upper(), float(val))
        for gene, val in query_vec.items()
        if math.isfinite(val) and val < 0.0
    ]
    pos.sort(key=lambda kv: (-kv[1], kv[0]))
    neg.sort(key=lambda kv: (kv[1], kv[0]))
    return [g for g, _ in pos[:top_n]], [g for g, _ in neg[:top_n]]


def compute_xsum(
    query_vec: Mapping[str, float],
    ref_vec: Mapping[str, float],
    top_n: int = 150,
) -> float:
    """Compute eXtreme Sum connectivity ``sum_{U_q} r_g - sum_{D_q} r_g``."""
    u_q, d_q = _select_extreme_sets(query_vec, top_n=top_n)
    ref_upper = {gene.upper(): float(val) for gene, val in ref_vec.items() if math.isfinite(val)}
    score = sum(ref_upper.get(g, 0.0) for g in u_q) - sum(ref_upper.get(g, 0.0) for g in d_q)
    return float(score)


def compute_xcos(
    query_vec: Mapping[str, float],
    ref_vec: Mapping[str, float],
    top_n: int = 150,
    eps: float = 1e-12,
) -> float:
    """Compute eXtreme Cosine connectivity over ``S_q = U_q U D_q`` in ``[-1, +1]``."""
    u_q, d_q = _select_extreme_sets(query_vec, top_n=top_n)
    support = u_q + d_q
    if not support:
        return 0.0

    q_upper = {gene.upper(): float(val) for gene, val in query_vec.items() if math.isfinite(val)}
    r_upper = {gene.upper(): float(val) for gene, val in ref_vec.items() if math.isfinite(val)}

    q_arr = np.array([q_upper[g] for g in support], dtype=np.float64)
    r_arr = np.array([r_upper.get(g, 0.0) for g in support], dtype=np.float64)
    denom = float(np.linalg.norm(q_arr) * np.linalg.norm(r_arr)) + eps
    score = float(np.dot(q_arr, r_arr) / denom)
    return float(max(-1.0, min(1.0, score)))


def robust_zscore(
    vec: NDArray[Any] | Sequence[float],
    eps: float = 1e-8,
) -> NDArray[np.float64]:
    """Standardize a 1D vector with median / ``1.4826 * MAD`` and zero-MAD fallback.

    Guards against ``MAD == 0`` on sparse vectors (>50% equal to median) by
    falling back to robust scale over the non-median support (nonzero MAD ->
    IQR / 1.349 -> std -> mean absolute deviation), guaranteeing finite output.
    """
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"vec must be 1D (got shape {arr.shape})")
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("vec must contain only finite values")

    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    if mad > 0.0:
        scale = 1.4826 * mad + eps
    else:
        non_med = arr[arr != med]
        if non_med.size == 0:
            return np.zeros_like(arr, dtype=np.float64)
        nz_mad = float(np.median(np.abs(non_med - med)))
        nz_iqr = float(np.percentile(non_med, 75) - np.percentile(non_med, 25))
        nz_std = float(np.std(non_med))
        if nz_mad > 0.0:
            fallback = 1.4826 * nz_mad
        elif nz_iqr > 0.0:
            fallback = nz_iqr / 1.349
        elif nz_std > 0.0:
            fallback = nz_std
        else:
            fallback = float(np.mean(np.abs(non_med - med)))
        scale = fallback + eps

    return ((arr - med) / scale).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Adjustment #3: Pooled Szalai viability/stress guardrail
# ---------------------------------------------------------------------------


def compute_szalai_raw_cosine(
    profile: Mapping[str, float],
    eps: float = 1e-12,
) -> float:
    """Compute raw cosine projection ``v_k`` onto the Szalai stress/viability vector."""
    prof_upper = {
        gene.upper(): float(val) for gene, val in profile.items() if math.isfinite(val)
    }
    if not prof_upper:
        return 0.0

    norm_r = math.sqrt(sum(val * val for val in prof_upper.values()))
    norm_v = math.sqrt(float(len(SZALAI_STRESS_UP) + len(SZALAI_PROLIF_DOWN)))
    dot = sum(prof_upper.get(g, 0.0) for g in SZALAI_STRESS_UP) - sum(
        prof_upper.get(g, 0.0) for g in SZALAI_PROLIF_DOWN
    )
    score = dot / (norm_r * norm_v + eps)
    return float(max(-1.0, min(1.0, score)))


def compute_pooled_szalai_scores(
    profiles_by_key: Mapping[str, Mapping[str, float]],
    *,
    eps: float = 1e-8,
) -> dict[str, dict[str, Any]]:
    """Compute raw Szalai cosines and POOLED robust Z-scores across all profiles.

    Crucial scientific guardrail (Adjustment #3): median and MAD are computed
    ONCE across all pooled drug profiles (all branches and concentrations
    combined), never standardized separately within ``0.5 uM`` vs ``1.0 uM``.
    """
    keys = list(profiles_by_key.keys())
    if not keys:
        return {}

    raw_vals = np.array(
        [compute_szalai_raw_cosine(profiles_by_key[k]) for k in keys],
        dtype=np.float64,
    )
    z_vals = robust_zscore(raw_vals, eps=eps)

    results: dict[str, dict[str, Any]] = {}
    for idx, key in enumerate(keys):
        prof_upper = {
            g.upper(): float(v)
            for g, v in profiles_by_key[key].items()
            if math.isfinite(v)
        }
        triggered: list[str] = [
            f"+{g}" for g in SZALAI_STRESS_UP if prof_upper.get(g, 0.0) > 0.0
        ] + [f"-{g}" for g in SZALAI_PROLIF_DOWN if prof_upper.get(g, 0.0) < 0.0]
        results[key] = {
            "raw_cosine": float(raw_vals[idx]),
            "viability_stress_score": float(z_vals[idx]),
            "stress_genes_triggered": triggered,
        }
    return results


# ---------------------------------------------------------------------------
# Adjustment #4: Gate 2 ranking (no double weighting) & k562 Stage 2 sign audit
# ---------------------------------------------------------------------------


def _midrank_for_target(scores_by_drug: Mapping[str, float], target_drug: str) -> float:
    """Return 1-indexed midrank (average rank on ties; best=1.0) for ``target_drug``."""
    target_score = float(scores_by_drug[target_drug])
    n_strictly_higher = sum(1 for val in scores_by_drug.values() if float(val) > target_score)
    n_equal = sum(1 for val in scores_by_drug.values() if float(val) == target_score)
    return float(1 + n_strictly_higher + 0.5 * (n_equal - 1))


def _score_stage2_pair(
    query_lfc: Mapping[str, float],
    ref_lfc: Mapping[str, float],
    *,
    top_n: int = 150,
) -> tuple[float, float]:
    """Compute Stage 2 ``(XSum, XCos)`` after shared-gene intersection & robust Z-score."""
    q_upper = {g.upper(): float(v) for g, v in query_lfc.items() if math.isfinite(v)}
    r_upper = {g.upper(): float(v) for g, v in ref_lfc.items() if math.isfinite(v)}
    common = sorted(set(q_upper.keys()) & set(r_upper.keys()))
    if not common:
        return 0.0, 0.0

    q_z = robust_zscore(np.array([q_upper[g] for g in common], dtype=np.float64))
    r_z = robust_zscore(np.array([r_upper[g] for g in common], dtype=np.float64))
    q_map = {g: float(q_z[i]) for i, g in enumerate(common)}
    r_map = {g: float(r_z[i]) for i, g in enumerate(common)}
    return compute_xsum(q_map, r_map, top_n=top_n), compute_xcos(q_map, r_map, top_n=top_n)


def _summarize_ranking_metric(
    scores_matrix: Mapping[str, Mapping[str, float]],
    positive_pairs: Mapping[str, str],
) -> dict[str, Any]:
    """Compute per-query ranks, unbiased 3-pair MRR, and 4-query MRR."""
    per_query: dict[str, dict[str, Any]] = {}
    for gene, target_drug in positive_pairs.items():
        drug_scores = scores_matrix[gene]
        if target_drug not in drug_scores:
            raise KeyError(f"Target drug {target_drug!r} missing from candidate scores for {gene}")
        rank = _midrank_for_target(drug_scores, target_drug)
        ordered = sorted(drug_scores.items(), key=lambda kv: (-float(kv[1]), kv[0]))
        per_query[gene] = {
            "target_drug": target_drug,
            "rank": float(rank),
            "target_score": float(drug_scores[target_drug]),
            "is_top3": bool(rank <= 3.0),
            "top3_drugs": [{"drug": name, "score": float(sc)} for name, sc in ordered[:3]],
        }

    # Group queries by target_drug so Imatinib (ABL1 + BCR) receives 1/3 weight,
    # equal to Vorinostat (HDAC1) and Everolimus (MTOR).
    by_drug: dict[str, list[float]] = {}
    for info in per_query.values():
        drug_name = str(info["target_drug"])
        by_drug.setdefault(drug_name, []).append(float(info["rank"]))

    pair_rrs_mean: list[float] = []
    pair_rrs_best: list[float] = []
    top3_hits_3_pairs = 0
    for ranks in by_drug.values():
        pair_rrs_mean.append(float(np.mean([1.0 / r for r in ranks])))
        best_r = min(ranks)
        pair_rrs_best.append(1.0 / best_r)
        if best_r <= 3.0:
            top3_hits_3_pairs += 1

    all_ranks = [float(info["rank"]) for info in per_query.values()]
    mrr_3_pairs = float(np.mean(pair_rrs_mean)) if pair_rrs_mean else 0.0
    mrr_3_pairs_best = float(np.mean(pair_rrs_best)) if pair_rrs_best else 0.0
    mrr_4_queries = float(np.mean([1.0 / r for r in all_ranks])) if all_ranks else 0.0
    top3_hits_4_queries = sum(1 for r in all_ranks if r <= 3.0)

    return {
        "per_query": per_query,
        "mrr_3_pairs": mrr_3_pairs,
        "mrr_3_pairs_best_bcr_abl": mrr_3_pairs_best,
        "mrr_4_queries": mrr_4_queries,
        "top3_hits_3_pairs": int(top3_hits_3_pairs),
        "top3_hits_4_queries": int(top3_hits_4_queries),
    }


def evaluate_gate2_combo(
    crispr_stage1: Mapping[str, Mapping[str, float]],
    drug_stage1_15: Mapping[str, Mapping[str, float]],
    *,
    branch: str,
    concentration_um: float,
    crispr_stage2: Mapping[str, Mapping[str, float]] | None = None,
    drug_stage2_15: Mapping[str, Mapping[str, float]] | None = None,
    pooled_szalai_for_combo: Mapping[str, Mapping[str, Any]] | None = None,
    positive_pairs: Mapping[str, str] = GATE2_POSITIVE_PAIRS,
    top_n: int = 150,
) -> dict[str, Any]:
    """Evaluate one Gate 2 ``(branch, concentration)`` combo across all 4 CRISPRi queries."""
    s1_xsum_matrix: dict[str, dict[str, float]] = {}
    s1_xcos_matrix: dict[str, dict[str, float]] = {}
    for gene in positive_pairs:
        q_vec = crispr_stage1[gene]
        s1_xsum_matrix[gene] = {
            drug: compute_xsum(q_vec, d_vec, top_n=top_n)
            for drug, d_vec in drug_stage1_15.items()
        }
        s1_xcos_matrix[gene] = {
            drug: compute_xcos(q_vec, d_vec, top_n=top_n)
            for drug, d_vec in drug_stage1_15.items()
        }

    result: dict[str, Any] = {
        "branch": branch,
        "concentration_um": float(concentration_um),
        "n_drugs": len(drug_stage1_15),
        "stage1_xsum": _summarize_ranking_metric(s1_xsum_matrix, positive_pairs),
        "stage1_xcos": _summarize_ranking_metric(s1_xcos_matrix, positive_pairs),
    }

    if crispr_stage2 is not None and drug_stage2_15 is not None:
        s2_xsum_matrix: dict[str, dict[str, float]] = {}
        s2_xcos_matrix: dict[str, dict[str, float]] = {}
        for gene in positive_pairs:
            q_lfc = crispr_stage2[gene]
            s2_xsum_matrix[gene] = {}
            s2_xcos_matrix[gene] = {}
            for drug, d_lfc in drug_stage2_15.items():
                xs, xc = _score_stage2_pair(q_lfc, d_lfc, top_n=top_n)
                s2_xsum_matrix[gene][drug] = xs
                s2_xcos_matrix[gene][drug] = xc
        result["stage2_xsum_diagnostic"] = _summarize_ranking_metric(
            s2_xsum_matrix, positive_pairs
        )
        result["stage2_xcos_diagnostic"] = _summarize_ranking_metric(
            s2_xcos_matrix, positive_pairs
        )

    if pooled_szalai_for_combo is not None:
        positive_drugs = set(positive_pairs.values())
        distractor_z: list[float] = []
        distractor_raw: list[float] = []
        positive_z: list[float] = []
        positive_raw: list[float] = []
        for drug_name, info in pooled_szalai_for_combo.items():
            z_val = float(info["viability_stress_score"])
            r_val = float(info["raw_cosine"])
            if drug_name in positive_drugs:
                positive_z.append(z_val)
                positive_raw.append(r_val)
            else:
                distractor_z.append(z_val)
                distractor_raw.append(r_val)
        result["szalai_pooled_summary"] = {
            "distractor_mean_raw_cosine": float(np.mean(distractor_raw))
            if distractor_raw
            else 0.0,
            "distractor_mean_z": float(np.mean(distractor_z)) if distractor_z else 0.0,
            "distractor_max_z": float(np.max(distractor_z)) if distractor_z else 0.0,
            "n_distractors_z_gt_2": int(sum(1 for z in distractor_z if z > 2.0)),
            "positive_mean_raw_cosine": float(np.mean(positive_raw)) if positive_raw else 0.0,
            "positive_mean_z": float(np.mean(positive_z)) if positive_z else 0.0,
            "per_drug": dict(pooled_szalai_for_combo),
        }

    return result


def select_gate2_winner(
    combo_summaries: Mapping[str, Mapping[str, Any]],
    *,
    stress_z_alert_threshold: float = 2.0,
    max_flagged_distractors: int = 4,
    min_anomalous_raw_cosine: float = 0.10,
    tie_tol: float = 1e-6,
) -> dict[str, Any]:
    """Select the winning Gate 2 ``(branch, concentration)`` configuration.

    Maximizes Stage 1 primary unbiased 3-pair MRR (``stage1_xsum.mrr_3_pairs``)
    without anomalous distractor cytotoxicity elevation, breaking ties
    explicitly in favor of ``0.5 uM`` (and ``tahoe_renorm`` on equal footing).
    Anomalous distractor stress requires either mean pooled Szalai Z above
    ``stress_z_alert_threshold`` OR at least ``max_flagged_distractors``
    distractors with ``Z > 2.0`` accompanied by non-trivial raw Szalai cosine
    (``>= min_anomalous_raw_cosine``), preventing tiny pooled MADs on benign
    drug panels from triggering spurious vetoes.
    """
    if not combo_summaries:
        raise ValueError("combo_summaries must be non-empty")

    rows: list[dict[str, Any]] = []
    for key, summary in combo_summaries.items():
        s1_xsum = summary["stage1_xsum"]
        s1_xcos = summary["stage1_xcos"]
        sz = summary.get("szalai_pooled_summary") or {}
        dist_mean_raw_cos = float(sz.get("distractor_mean_raw_cosine", 0.0))
        dist_mean_z = float(sz.get("distractor_mean_z", 0.0))
        n_flagged = int(sz.get("n_distractors_z_gt_2", 0))
        anomalous_stress = (dist_mean_z > stress_z_alert_threshold) or (
            n_flagged >= max_flagged_distractors and dist_mean_raw_cos >= min_anomalous_raw_cosine
        )
        rows.append(
            {
                "combo_key": key,
                "branch": str(summary["branch"]),
                "concentration_um": float(summary["concentration_um"]),
                "mrr_3_pairs": float(s1_xsum["mrr_3_pairs"]),
                "mrr_3_pairs_xcos": float(s1_xcos["mrr_3_pairs"]),
                "top3_hits_3_pairs": int(s1_xsum["top3_hits_3_pairs"]),
                "mrr_4_queries": float(s1_xsum["mrr_4_queries"]),
                "distractor_mean_raw_cosine": dist_mean_raw_cos,
                "distractor_mean_z": dist_mean_z,
                "n_distractors_z_gt_2": n_flagged,
                "anomalous_distractor_stress": bool(anomalous_stress),
            }
        )

    eligible = [row for row in rows if not row["anomalous_distractor_stress"]]
    pool = eligible if eligible else rows

    best_mrr = max(row["mrr_3_pairs"] for row in pool)

    def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        # Treat MRR values within tie_tol of best_mrr (or rounded to tie_tol) as tied.
        mrr_bucket = 0 if abs(row["mrr_3_pairs"] - best_mrr) <= tie_tol else 1
        mrr_quant = -round(row["mrr_3_pairs"] / max(tie_tol, 1e-12))
        return (
            1 if row["anomalous_distractor_stress"] else 0,
            mrr_bucket,
            mrr_quant if mrr_bucket == 1 else 0,
            -row["top3_hits_3_pairs"],
            abs(row["concentration_um"] - 0.5),
            0 if row["branch"] == "tahoe_renorm" else 1,
            -round(row["mrr_3_pairs_xcos"] / max(tie_tol, 1e-12)),
            row["distractor_mean_z"],
            row["combo_key"],
        )

    ranked = sorted(rows, key=_rank_key)
    winner = ranked[0]
    return {
        "winner_key": winner["combo_key"],
        "winner_branch": winner["branch"],
        "winner_concentration_um": winner["concentration_um"],
        "winner_mrr_3_pairs": winner["mrr_3_pairs"],
        "winner_top3_hits_3_pairs": winner["top3_hits_3_pairs"],
        "all_combos_had_anomalous_stress": not bool(eligible),
        "rationale": (
            f"Selected {winner['combo_key']!r} (branch={winner['branch']}, "
            f"conc={winner['concentration_um']:g} uM): Stage 1 XSum MRR_3_pairs="
            f"{winner['mrr_3_pairs']:.4f}, Top-3 hits={winner['top3_hits_3_pairs']}/3, "
            f"distractor mean pooled Szalai Z={winner['distractor_mean_z']:.3f}."
        ),
        "ranking_table": ranked,
    }


def audit_k562_decoder_signs(
    records: Sequence[Mapping[str, Any]],
    controls_k562: Mapping[str, Any],
    k562_decoder: Any,
    k562_mean_deltas: Mapping[str, float],
) -> dict[str, Any]:
    """Audit Stage 2 ``k562`` ExpressionDecoder residual signs on real Stage 1 outputs.

    Addresses the S1A open item: verify whether ``decoders/k562/model.safetensors``
    produces positive residual deltas for ``+GENE`` and negative residual deltas
    for ``-GENE`` at real K562 Stage 1 sequence lengths (12,142 UMI scale).
    """
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline, parse_stage1_genes

    k562_genes: list[str] = list(controls_k562["genes"])
    gene_to_idx = {gene.upper(): idx for idx, gene in enumerate(k562_genes)}

    up_deltas: list[float] = []
    down_deltas: list[float] = []
    rank_cutoffs = (50, 150, 500)
    up_by_cutoff: dict[int, list[float]] = {c: [] for c in rank_cutoffs}
    down_by_cutoff: dict[int, list[float]] = {c: [] for c in rank_cutoffs}
    n_up_list: list[int] = []
    n_down_list: list[int] = []
    min_pred_expr = float("inf")
    all_finite = True

    for rec in records:
        if rec.get("error"):
            continue
        cell_idx = int(rec["cell_idx"])
        ctrl_expr = _extract_cell_expression(controls_k562, cell_idx)
        baseline = compute_mean_shift_baseline(ctrl_expr, k562_genes, k562_mean_deltas)

        if "up_genes" in rec and "down_genes" in rec:
            up = [str(g).upper() for g in rec["up_genes"] if str(g).upper() in gene_to_idx]
            down = [str(g).upper() for g in rec["down_genes"] if str(g).upper() in gene_to_idx]
        else:
            up, down = parse_stage1_genes(str(rec.get("raw_text") or ""), gene_to_idx)

        n_up_list.append(len(up))
        n_down_list.append(len(down))
        if not up and not down:
            continue

        pred_expr, _pred_lfc = k562_decoder.reconstruct((up, down), k562_genes, ctrl_expr, baseline)
        if not np.all(np.isfinite(pred_expr)):
            all_finite = False
        min_pred_expr = min(min_pred_expr, float(np.min(pred_expr)))
        residual_delta = pred_expr - baseline

        up_set = set(up)
        down_set = set(down)
        seen_up: set[str] = set()
        for rank, gene in enumerate(up):
            if gene in seen_up or gene in down_set:
                continue
            seen_up.add(gene)
            val = float(residual_delta[gene_to_idx[gene]])
            up_deltas.append(val)
            for cutoff in rank_cutoffs:
                if rank < cutoff:
                    up_by_cutoff[cutoff].append(val)
        seen_down: set[str] = set()
        for rank, gene in enumerate(down):
            if gene in seen_down or gene in up_set:
                continue
            seen_down.add(gene)
            val = float(residual_delta[gene_to_idx[gene]])
            down_deltas.append(val)
            for cutoff in rank_cutoffs:
                if rank < cutoff:
                    down_by_cutoff[cutoff].append(val)

    n_up_checked = len(up_deltas)
    n_down_checked = len(down_deltas)
    up_pos = sum(1 for d in up_deltas if d > 0.0)
    down_neg = sum(1 for d in down_deltas if d < 0.0)
    total_checked = n_up_checked + n_down_checked

    up_pos_frac = (up_pos / n_up_checked) if n_up_checked > 0 else 0.0
    down_neg_frac = (down_neg / n_down_checked) if n_down_checked > 0 else 0.0
    overall_frac = ((up_pos + down_neg) / total_checked) if total_checked > 0 else 0.0

    by_rank_cutoff: dict[str, dict[str, float | int]] = {}
    for cutoff in rank_cutoffs:
        u_vals = up_by_cutoff[cutoff]
        d_vals = down_by_cutoff[cutoff]
        u_pos_c = sum(1 for d in u_vals if d > 0.0)
        d_neg_c = sum(1 for d in d_vals if d < 0.0)
        tot_c = len(u_vals) + len(d_vals)
        by_rank_cutoff[f"rank_lt_{cutoff}"] = {
            "n_up_checked": len(u_vals),
            "n_down_checked": len(d_vals),
            "up_positive_fraction": (u_pos_c / len(u_vals)) if u_vals else 0.0,
            "down_negative_fraction": (d_neg_c / len(d_vals)) if d_vals else 0.0,
            "overall_sign_coherent_fraction": ((u_pos_c + d_neg_c) / tot_c) if tot_c else 0.0,
            "up_delta_mean": float(np.mean(u_vals)) if u_vals else 0.0,
            "down_delta_mean": float(np.mean(d_vals)) if d_vals else 0.0,
        }

    top150_frac = float(by_rank_cutoff["rank_lt_150"]["overall_sign_coherent_fraction"])
    return {
        "n_generations": len(n_up_list),
        "mean_n_up": float(np.mean(n_up_list)) if n_up_list else 0.0,
        "mean_n_down": float(np.mean(n_down_list)) if n_down_list else 0.0,
        "total_up_checked": n_up_checked,
        "total_down_checked": n_down_checked,
        "up_positive_count": up_pos,
        "up_positive_fraction": float(up_pos_frac),
        "down_negative_count": down_neg,
        "down_negative_fraction": float(down_neg_frac),
        "overall_sign_coherent_fraction": float(overall_frac),
        "up_delta_mean": float(np.mean(up_deltas)) if up_deltas else 0.0,
        "up_delta_median": float(np.median(up_deltas)) if up_deltas else 0.0,
        "down_delta_mean": float(np.mean(down_deltas)) if down_deltas else 0.0,
        "down_delta_median": float(np.median(down_deltas)) if down_deltas else 0.0,
        "by_rank_cutoff": by_rank_cutoff,
        "min_predicted_expr": float(min_pred_expr) if math.isfinite(min_pred_expr) else 0.0,
        "all_predicted_expr_non_negative": bool(
            min_pred_expr >= 0.0 if math.isfinite(min_pred_expr) else True
        ),
        "all_predicted_expr_non_negative_f32_tol": bool(
            min_pred_expr >= -1e-6 if math.isfinite(min_pred_expr) else True
        ),
        "all_finite": bool(all_finite),
        "sign_inversion_detected": bool(total_checked > 0 and top150_frac < 0.5),
    }


# ---------------------------------------------------------------------------
# Adjustment #5: Gate 3 max_new_tokens & inclusive + disjoint stability
# ---------------------------------------------------------------------------


def compute_max_new_tokens_recommendation(token_counts: Sequence[int]) -> dict[str, Any]:
    """Compute length percentiles and ``ceil(P99 * 1.25 / 256) * 256`` cap."""
    if not token_counts:
        raise ValueError("token_counts must be non-empty")
    arr = np.asarray(token_counts, dtype=np.float64)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("token_counts must be a 1D sequence of non-negative finite integers")

    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_tok = int(np.max(arr))
    recommended = max(256, int(math.ceil((p99 * 1.25) / 256.0) * 256))
    n_hit_cap = int(np.sum(arr >= PILOT_MAX_NEW_TOKENS))

    return {
        "n_samples": int(arr.size),
        "mean_tokens": float(np.mean(arr)),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max_tokens": max_tok,
        "n_hit_pilot_cap": n_hit_cap,
        "recommended_max_new_tokens": recommended,
    }


def signed_jaccard(
    list_a: Sequence[str],
    list_b: Sequence[str],
    top_k: int,
) -> float:
    """Compute signed Top-k Jaccard similarity ``|A_k ∩ B_k| / |A_k U B_k|``."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1 (got {top_k})")
    set_a = set(list_a[:top_k])
    set_b = set(list_b[:top_k])
    union = set_a | set_b
    if not union:
        return 0.0
    return float(len(set_a & set_b) / len(union))


def rank_biased_overlap(
    list_a: Sequence[str],
    list_b: Sequence[str],
    *,
    p: float = 0.9,
    depth: int = 50,
) -> float:
    """Compute finite-depth normalized Rank-Biased Overlap (Webber et al., 2010).

    Evaluates ``((1 - p) * sum_{d=1..D} p^{d-1} * |A_{1:d} ∩ B_{1:d}| / d) / (1 - p^D)``
    where ``D = min(depth, max(len(A), len(B)))``. Normalizing by the exact
    finite-depth weight mass ``1 - p^D`` ensures identical non-empty rankings
    score ``1.0`` and disjoint rankings score ``0.0``.
    """
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must lie strictly in (0, 1) (got {p!r})")
    if depth < 1:
        raise ValueError(f"depth must be >= 1 (got {depth})")

    a = list(list_a[:depth])
    b = list(list_b[:depth])
    eff_depth = min(depth, max(len(a), len(b)))
    if eff_depth == 0:
        return 0.0

    seen_a: set[str] = set()
    seen_b: set[str] = set()
    overlap = 0
    weighted_sum = 0.0
    weight = 1.0 - p
    weight_total = 0.0

    for d in range(1, eff_depth + 1):
        if d <= len(a):
            item_a = a[d - 1]
            if item_a not in seen_a:
                seen_a.add(item_a)
                if item_a in seen_b:
                    overlap += 1
        if d <= len(b):
            item_b = b[d - 1]
            if item_b not in seen_b:
                seen_b.add(item_b)
                if item_b in seen_a:
                    overlap += 1
        weighted_sum += weight * (overlap / d)
        weight_total += weight
        weight *= p

    if weight_total <= 0.0:
        return 0.0
    return float(max(0.0, min(1.0, weighted_sum / weight_total)))


def _average_ranks(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute 1-indexed average ranks with tie handling in pure NumPy."""
    n = arr.size
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_pearson(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    """Compute Pearson correlation in pure NumPy, returning 0.0 on zero variance."""
    if x.size < 2 or y.size < 2:
        return 0.0
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    val = float(np.dot(dx, dy) / denom)
    return float(max(-1.0, min(1.0, val)))


def consensus_pearson_spearman(
    w_a: Mapping[str, float],
    w_b: Mapping[str, float],
) -> dict[str, float]:
    """Compute Pearson and Spearman correlation between two consensus weight dicts."""
    genes = sorted(set(w_a.keys()) | set(w_b.keys()))
    if len(genes) < 2:
        return {"pearson": 0.0, "spearman": 0.0, "n_union_genes": float(len(genes))}

    va = np.array([float(w_a.get(g, 0.0)) for g in genes], dtype=np.float64)
    vb = np.array([float(w_b.get(g, 0.0)) for g in genes], dtype=np.float64)
    pearson = _safe_pearson(va, vb)
    spearman = _safe_pearson(_average_ranks(va), _average_ranks(vb))
    return {"pearson": pearson, "spearman": spearman, "n_union_genes": float(len(genes))}


def _array_to_ranked_signed_tokens(
    vec: NDArray[np.float64],
    genes: Sequence[str],
    top_k: int,
) -> list[str]:
    """Fast deterministic Top-k signed token list from a dense consensus vector."""
    nz_indices = np.flatnonzero(vec)
    if nz_indices.size == 0:
        return []
    pairs = [(genes[int(i)], float(vec[int(i)])) for i in nz_indices]
    pairs.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
    return [f"+{g}" if w > 0.0 else f"-{g}" for g, w in pairs[:top_k]]


def _compare_dense_consensus(
    vec_a: NDArray[np.float64],
    vec_b: NDArray[np.float64],
    genes: Sequence[str],
) -> dict[str, float]:
    """Compare two consensus vectors across Jaccard, RBO, Pearson, and Spearman."""
    tok_a = _array_to_ranked_signed_tokens(vec_a, genes, top_k=150)
    tok_b = _array_to_ranked_signed_tokens(vec_b, genes, top_k=150)

    # Restrict correlation to the union support where at least one vector is non-zero,
    # matching consensus_pearson_spearman(w_a, w_b) exactly.
    union_mask = (vec_a != 0.0) | (vec_b != 0.0)
    n_union = int(np.sum(union_mask))
    if n_union >= 2:
        va = vec_a[union_mask]
        vb = vec_b[union_mask]
        pearson = _safe_pearson(va, vb)
        spearman = _safe_pearson(_average_ranks(va), _average_ranks(vb))
    else:
        pearson = 0.0
        spearman = 0.0

    return {
        "top50_jaccard": signed_jaccard(tok_a, tok_b, top_k=50),
        "top150_jaccard": signed_jaccard(tok_a, tok_b, top_k=150),
        "top50_rbo_09": rank_biased_overlap(tok_a, tok_b, p=0.9, depth=50),
        "top150_rbo_09": rank_biased_overlap(tok_a, tok_b, p=0.9, depth=150),
        "w_bar_pearson": pearson,
        "w_bar_spearman": spearman,
    }


def _aggregate_metric_dicts(metric_dicts: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    """Compute mean and population std across a sequence of metric dictionaries."""
    if not metric_dicts:
        return {"n_combinations": 0}
    keys = list(metric_dicts[0].keys())
    summary: dict[str, Any] = {"n_combinations": len(metric_dicts)}
    for key in keys:
        vals = np.array([float(d[key]) for d in metric_dicts], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.mean(vals))
        summary[f"{key}_std"] = float(np.std(vals))
    return summary


def evaluate_gate3_stability(
    replicates_10: Sequence[tuple[Sequence[str], Sequence[str]]],
    *,
    subset_sizes: tuple[int, ...] = (1, 3, 5),
    stability_threshold: float = 0.85,
) -> dict[str, Any]:
    """Evaluate BOTH inclusive and disjoint out-of-sample stability over replicates.

    For ``M = len(replicates_10)`` (standard Gate 3: ``M = 10``) and each
    ``n in subset_sizes`` (``1, 3, 5``):
    - **inclusive**: every exact ``C(M, n)`` subset vs the full ``M``-replicate
      consensus.
    - **disjoint** (Adjustment #5): every exact ``C(M, n)`` subset vs the
      disjoint complement of ``M - n`` remaining replicates (``1 vs 9``,
      ``3 vs 7``, ``5 vs 5``), removing overlap inflation.
    """
    n_total = len(replicates_10)
    if n_total < 2:
        raise ValueError(f"At least 2 replicates are required (got {n_total})")
    for n in subset_sizes:
        if n < 1 or n >= n_total:
            raise ValueError(
                f"Each subset size n must satisfy 1 <= n < len(replicates) "
                f"(got n={n}, len={n_total})"
            )

    rep_vecs = [stage1_to_weighted_vector(up, down) for up, down in replicates_10]
    all_genes = sorted({gene for vec in rep_vecs for gene in vec})
    gene_to_col = {gene: idx for idx, gene in enumerate(all_genes)}

    mat = np.zeros((n_total, len(all_genes)), dtype=np.float64)
    for row_idx, vec in enumerate(rep_vecs):
        for gene, weight in vec.items():
            mat[row_idx, gene_to_col[gene]] = weight

    full_sum = np.sum(mat, axis=0)
    full_mean = full_sum / float(n_total)

    inclusive_by_n: dict[str, dict[str, Any]] = {}
    disjoint_by_n: dict[str, dict[str, Any]] = {}

    for n in subset_sizes:
        inc_metrics: list[dict[str, float]] = []
        disj_metrics: list[dict[str, float]] = []
        comp_n = float(n_total - n)
        for combo in itertools.combinations(range(n_total), n):
            sub_sum = np.sum(mat[list(combo)], axis=0)
            sub_mean = sub_sum / float(n)
            comp_mean = (full_sum - sub_sum) / comp_n

            inc_metrics.append(_compare_dense_consensus(sub_mean, full_mean, all_genes))
            disj_metrics.append(_compare_dense_consensus(sub_mean, comp_mean, all_genes))

        inclusive_by_n[str(n)] = _aggregate_metric_dicts(inc_metrics)
        disjoint_by_n[str(n)] = _aggregate_metric_dicts(disj_metrics)

    n3_inc_pearson = float(inclusive_by_n.get("3", {}).get("w_bar_pearson_mean", 0.0))
    n3_inc_rbo = float(inclusive_by_n.get("3", {}).get("top50_rbo_09_mean", 0.0))
    n3_disj_pearson = float(disjoint_by_n.get("3", {}).get("w_bar_pearson_mean", 0.0))
    n3_disj_rbo = float(disjoint_by_n.get("3", {}).get("top50_rbo_09_mean", 0.0))

    meets_inclusive = (n3_inc_pearson >= stability_threshold) or (
        n3_inc_rbo >= stability_threshold
    )
    meets_disjoint = (n3_disj_pearson >= stability_threshold) or (
        n3_disj_rbo >= stability_threshold
    )

    return {
        "n_replicates": n_total,
        "n_union_genes": len(all_genes),
        "stability_threshold": float(stability_threshold),
        "inclusive": inclusive_by_n,
        "disjoint": disjoint_by_n,
        "n3_meets_threshold_inclusive": bool(meets_inclusive),
        "n3_meets_threshold_disjoint": bool(meets_disjoint),
        "recommended_n_repeats": 3 if (meets_inclusive and meets_disjoint) else 5,
    }


def summarize_gate3_n_repeats(
    stability_by_perturbation: Mapping[str, Mapping[str, Any]],
    *,
    stability_threshold: float = 0.85,
) -> dict[str, Any]:
    """Aggregate Gate 3 inclusive and disjoint stability across all pilot perturbations."""
    if not stability_by_perturbation:
        return {
            "n_perturbations": 0,
            "recommended_n_repeats": 5,
            "rationale": "No 10-replicate perturbations available; defaulting to n_repeats=5.",
        }

    aggregate: dict[str, dict[str, dict[str, float]]] = {"inclusive": {}, "disjoint": {}}
    metric_names = (
        "top50_jaccard_mean",
        "top150_jaccard_mean",
        "top50_rbo_09_mean",
        "top150_rbo_09_mean",
        "w_bar_pearson_mean",
        "w_bar_spearman_mean",
    )

    for mode in ("inclusive", "disjoint"):
        for n_key in ("1", "3", "5"):
            mode_vals: dict[str, float] = {}
            for m_name in metric_names:
                vals = [
                    float(entry[mode][n_key][m_name])
                    for entry in stability_by_perturbation.values()
                    if n_key in entry.get(mode, {})
                ]
                if vals:
                    mode_vals[m_name] = float(np.mean(vals))
            if mode_vals:
                aggregate[mode][n_key] = mode_vals

    inc_n3 = aggregate["inclusive"].get("3", {})
    disj_n3 = aggregate["disjoint"].get("3", {})
    inc_n3_rbo = inc_n3.get("top50_rbo_09_mean", 0.0)
    inc_n3_pearson = inc_n3.get("w_bar_pearson_mean", 0.0)
    disj_n3_rbo = disj_n3.get("top50_rbo_09_mean", 0.0)
    disj_n3_pearson = disj_n3.get("w_bar_pearson_mean", 0.0)

    meets_inc = max(inc_n3_rbo, inc_n3_pearson) >= stability_threshold
    meets_disj = max(disj_n3_rbo, disj_n3_pearson) >= stability_threshold
    rec_n = 3 if (meets_inc and meets_disj) else 5

    return {
        "n_perturbations": len(stability_by_perturbation),
        "stability_threshold": float(stability_threshold),
        "aggregate_means": aggregate,
        "n3_meets_threshold_inclusive": bool(meets_inc),
        "n3_meets_threshold_disjoint": bool(meets_disj),
        "recommended_n_repeats": rec_n,
        "rationale": (
            f"Recommended n_repeats={rec_n} (threshold={stability_threshold:.2f}): "
            f"n=3 inclusive (RBO@50={inc_n3_rbo:.3f}, Pearson={inc_n3_pearson:.3f}), "
            f"n=3 disjoint out-of-sample (RBO@50={disj_n3_rbo:.3f}, "
            f"Pearson={disj_n3_pearson:.3f})."
        ),
    }


# ---------------------------------------------------------------------------
# Adjustment #6: Pure-CPU offline analysis runner (--stage analyze)
# ---------------------------------------------------------------------------


def load_local_cellgemma_artifacts(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Load CellGemma controls, KG sentences, mean deltas, and Stage 2 NumPy decoders.

    If ``artifacts_dir`` is provided and contains the files, loads 100% offline
    with zero network access. Otherwise resolves files via
    ``huggingface_hub.hf_hub_download`` pinned to ``MODEL_REVISION``.
    """
    from phenocel.inference.decoder_numpy import NumPyExpressionDecoder

    def _resolve(rel_path: str) -> Path:
        if artifacts_dir is not None:
            candidate = artifacts_dir / rel_path
            if candidate.exists():
                return candidate
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=MODEL_ID,
            filename=rel_path,
            revision=MODEL_REVISION,
        )
        return Path(downloaded)

    controls_all = json.loads(_resolve("controls_sample.json").read_text(encoding="utf-8"))
    kg_sentences = json.loads(_resolve("kg_sentences.json").read_text(encoding="utf-8"))

    decoders: dict[str, NumPyExpressionDecoder] = {}
    decoders_mean_deltas: dict[str, dict[str, float]] = {}
    for dec_name in ("tahoe", "sciplex", "k562"):
        mean_delta_path = _resolve(f"decoders/{dec_name}/mean_delta_global.json")
        config_path = _resolve(f"decoders/{dec_name}/config.json")
        weights_path = _resolve(f"decoders/{dec_name}/model.safetensors")
        decoders_mean_deltas[dec_name] = json.loads(mean_delta_path.read_text(encoding="utf-8"))
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        decoders[dec_name] = NumPyExpressionDecoder.from_safetensors(
            weights_path,
            input_dim=int(cfg["input_dim"]),
            hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
        )

    return {
        "controls_all": controls_all,
        "kg_sentences": kg_sentences,
        "decoders": decoders,
        "decoders_mean_deltas": decoders_mean_deltas,
    }


def _load_records_file(input_dir: Path, stem: str) -> list[dict[str, Any]] | None:
    """Load records from ``{stem}.jsonl`` or ``{stem}.json`` inside ``input_dir``."""
    jsonl_path = input_dir / f"{stem}.jsonl"
    if jsonl_path.exists():
        records: list[dict[str, Any]] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
        return records

    json_path = input_dir / f"{stem}.json"
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
        if isinstance(payload, Mapping) and "records" in payload:
            return list(payload["records"])
    return None


def _reconstruct_branch_stage2_lfc(
    *,
    branch: str,
    cell_idx: int,
    raw_text: str,
    controls_all: Mapping[str, Any],
    decoders: Mapping[str, Any],
    decoders_mean_deltas: Mapping[str, Mapping[str, float]],
) -> tuple[list[str], NDArray[np.float32]]:
    """Reconstruct Stage 2 LFC vector for one generation using ``NumPyExpressionDecoder``."""
    from phenocel.inference.prompt_builder import compute_mean_shift_baseline

    k562_genes: list[str] = list(controls_all["k562"]["genes"])
    tahoe_genes: list[str] = list(controls_all["tahoe"]["genes"])
    sciplex_genes: list[str] = list(decoders_mean_deltas["sciplex"].keys())

    if branch == "k562_crispr":
        ctrl_expr = _extract_cell_expression(controls_all["k562"], cell_idx)
        genes = k562_genes
        decoder_name = "k562"
    elif branch == "tahoe_native":
        ctrl_expr = _extract_cell_expression(controls_all["tahoe"], cell_idx)
        genes = tahoe_genes
        decoder_name = "tahoe"
    elif branch == "tahoe_renorm":
        k_ctrl = _extract_cell_expression(controls_all["k562"], cell_idx)
        ctrl_expr = renormalize_expression_to_umi(k_ctrl, k562_genes, tahoe_genes, TAHOE_TARGET_UMI)
        genes = tahoe_genes
        decoder_name = "tahoe"
    elif branch == "sciplex_renorm":
        k_ctrl = _extract_cell_expression(controls_all["k562"], cell_idx)
        ctrl_expr = renormalize_expression_to_umi(
            k_ctrl, k562_genes, sciplex_genes, SCIPLEX_TARGET_UMI
        )
        genes = sciplex_genes
        decoder_name = "sciplex"
    else:
        raise ValueError(f"Unsupported branch for Stage 2 reconstruction: {branch!r}")

    baseline = compute_mean_shift_baseline(ctrl_expr, genes, decoders_mean_deltas[decoder_name])
    _pred_expr, pred_lfc = decoders[decoder_name].reconstruct(raw_text, genes, ctrl_expr, baseline)
    return genes, pred_lfc


def run_cpu_analysis(
    input_dir: Path,
    output_path: Path = DEFAULT_BENCHMARK_OUTPUT,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all Gate 1, Gate 2, and Gate 3 analyses purely on CPU from cached GPU outputs.

    Expected input files inside ``input_dir``:
    - ``gate1_results.json`` (optional): ``{"engines": {"<name>": {"wall_time_sec": ...,
      "records": [...]}}}``.
    - ``gate2_3_results.jsonl`` or ``gate2_3_results.json`` (optional): records with
      ``task_id``, ``branch``, ``perturbation_name``, ``concentration_um``, ``cell_idx``,
      ``raw_text``, ``n_generated_tokens``, ``error``.
    """
    from phenocel.inference.prompt_builder import parse_stage1_genes

    artifacts = load_local_cellgemma_artifacts(artifacts_dir=artifacts_dir)
    controls_all = artifacts["controls_all"]
    decoders = artifacts["decoders"]
    decoders_mean_deltas = artifacts["decoders_mean_deltas"]

    tahoe_vocab = {g.upper() for g in controls_all["tahoe"]["genes"]}
    k562_vocab = {g.upper() for g in controls_all["k562"]["genes"]}
    sciplex_vocab = {g.upper() for g in decoders_mean_deltas["sciplex"]}
    union_vocab = tahoe_vocab | k562_vocab | sciplex_vocab | {
        g.upper() for g in artifacts["kg_sentences"]
    }

    report: dict[str, Any] = {
        "provenance": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "input_dir": input_dir.as_posix(),
            "umi_scales": {
                "tahoe_target_umi": TAHOE_TARGET_UMI,
                "k562_native_umi": K562_NATIVE_UMI,
                "sciplex_target_umi": SCIPLEX_TARGET_UMI,
            },
            "umi_calibration": {
                "k562_shared_genes_tahoe": len(k562_vocab & tahoe_vocab),
                "k562_shared_genes_sciplex": len(k562_vocab & sciplex_vocab),
                "k562_umi_mass_retained_tahoe_pct": float(
                    np.mean(
                        [
                            float(
                                np.sum(
                                    np.expm1(
                                        np.asarray(c["expression"], dtype=np.float64)[
                                            [
                                                i
                                                for i, g in enumerate(controls_all["k562"]["genes"])
                                                if g.upper() in tahoe_vocab
                                            ]
                                        ]
                                    )
                                )
                                / np.sum(np.expm1(np.asarray(c["expression"], dtype=np.float64)))
                            )
                            for c in controls_all["k562"]["cells"]
                        ]
                    )
                    * 100.0
                ),
                "k562_umi_mass_retained_sciplex_pct": float(
                    np.mean(
                        [
                            float(
                                np.sum(
                                    np.expm1(
                                        np.asarray(c["expression"], dtype=np.float64)[
                                            [
                                                i
                                                for i, g in enumerate(controls_all["k562"]["genes"])
                                                if g.upper() in sciplex_vocab
                                            ]
                                        ]
                                    )
                                )
                                / np.sum(np.expm1(np.asarray(c["expression"], dtype=np.float64)))
                            )
                            for c in controls_all["k562"]["cells"]
                        ]
                    )
                    * 100.0
                ),
                "sciplex_calibration_note": (
                    "SCIPLEX_TARGET_UMI=1000.0 calibrated from "
                    "decoders/sciplex/model.safetensors bn0.running_mean[12]=0.1482 "
                    "(vs tahoe=0.2198 at 1543.0 UMI and k562=0.7734 at 12142.0 UMI)."
                ),
            },
            "sampling_params": {
                "temperature": SAMPLING_TEMPERATURE,
                "top_p": SAMPLING_TOP_P,
                "top_k": SAMPLING_TOP_K,
                "pilot_max_new_tokens": PILOT_MAX_NEW_TOKENS,
            },
        },
        "gate1": None,
        "gate2": None,
        "gate3": None,
    }

    # --- Gate 1 analysis ---
    gate1_path = input_dir / "gate1_results.json"
    if gate1_path.exists():
        gate1_raw = json.loads(gate1_path.read_text(encoding="utf-8"))
        engines_raw: Mapping[str, Any] = gate1_raw.get("engines", gate1_raw)
        engine_summaries: dict[str, dict[str, Any]] = {}

        def _attach_engine_meta(
            summary: dict[str, Any], payload: Mapping[str, Any]
        ) -> dict[str, Any]:
            default_status = "ok" if payload.get("records") else "unknown"
            summary["status"] = str(payload.get("status", default_status))
            summary["error"] = payload.get("error")
            summary["gpu_name"] = payload.get("gpu_name")
            summary["package_versions"] = payload.get("package_versions")
            summary["model_load_time_s"] = payload.get("model_load_time_s")
            summary["generation_wall_time_s"] = payload.get("generation_wall_time_s")
            return summary

        # Evaluate transformers reference first if present so other engines are
        # checked for length and sign-ratio coherence against it.
        ref_summary: dict[str, Any] | None = None
        for ref_key in ("transformers", "transformers_batched"):
            if ref_key in engines_raw:
                ref_payload = engines_raw[ref_key]
                ref_summary = _attach_engine_meta(
                    evaluate_gate1_engine(
                        ref_key,
                        ref_payload.get("records", []),
                        union_vocab,
                        wall_time_sec=ref_payload.get("wall_time_sec"),
                    ),
                    ref_payload,
                )
                engine_summaries[ref_key] = ref_summary
                break

        for eng_name, eng_payload in engines_raw.items():
            if eng_name in engine_summaries:
                continue
            engine_summaries[eng_name] = _attach_engine_meta(
                evaluate_gate1_engine(
                    eng_name,
                    eng_payload.get("records", []),
                    union_vocab,
                    wall_time_sec=eng_payload.get("wall_time_sec"),
                    reference_summary=ref_summary,
                ),
                eng_payload,
            )

        report["gate1"] = {
            "engines": engine_summaries,
            "decision": select_gate1_winner(engine_summaries),
        }

    # --- Gate 2 & Gate 3 analysis ---
    g23_records = _load_records_file(input_dir, "gate2_3_results")
    if g23_records:
        vocab_by_branch = {
            "tahoe_renorm": tahoe_vocab,
            "tahoe_native": tahoe_vocab,
            "sciplex_renorm": sciplex_vocab,
            "k562_crispr": k562_vocab,
        }

        # Group valid records by (branch, conc, perturbation_name).
        grouped: dict[tuple[str, float | None, str], list[dict[str, Any]]] = {}
        token_counts_all: list[int] = []
        token_counts_by_branch: dict[str, list[int]] = {}
        token_counts_eos_only: list[int] = []
        token_counts_eos_by_branch: dict[str, list[int]] = {}
        valid_records: list[dict[str, Any]] = []
        k562_crispr_records: list[dict[str, Any]] = []

        for rec in g23_records:
            if rec.get("error"):
                continue
            valid_records.append(rec)
            branch = str(rec["branch"])
            conc_raw = rec.get("concentration_um")
            conc = float(conc_raw) if conc_raw is not None else None
            pert = str(rec["perturbation_name"])
            grouped.setdefault((branch, conc, pert), []).append(rec)

            raw_text = str(rec.get("raw_text") or "")
            tok_count = int(rec.get("n_generated_tokens") or len(raw_text.split()))
            token_counts_all.append(tok_count)
            token_counts_by_branch.setdefault(branch, []).append(tok_count)
            if str(rec.get("finish_reason") or "") != "length" and tok_count < PILOT_MAX_NEW_TOKENS:
                token_counts_eos_only.append(tok_count)
                token_counts_eos_by_branch.setdefault(branch, []).append(tok_count)
            if branch == "k562_crispr":
                k562_crispr_records.append(rec)

        # --- Gate 2: 3-cell consensus (cell_idx 0, 1, 2) ---
        crispr_s1: dict[str, dict[str, float]] = {}
        crispr_s2: dict[str, dict[str, float]] = {}
        for gene in GATE2_CRISPR_GENES:
            recs = [
                r
                for r in sorted(
                    grouped.get(("k562_crispr", None, gene), []),
                    key=lambda x: int(x["cell_idx"]),
                )
                if int(r["cell_idx"]) in (0, 1, 2)
            ]
            if not recs:
                continue
            parsed_reps = [
                parse_stage1_genes(str(r.get("raw_text") or ""), k562_vocab) for r in recs
            ]
            w_bar, _pi = aggregate_stage1_consensus(parsed_reps)
            crispr_s1[gene] = w_bar

            lfc_arrays: list[NDArray[np.float32]] = []
            lfc_genes: list[str] = []
            for r in recs:
                lfc_genes, pred_lfc = _reconstruct_branch_stage2_lfc(
                    branch="k562_crispr",
                    cell_idx=int(r["cell_idx"]),
                    raw_text=str(r.get("raw_text") or ""),
                    controls_all=controls_all,
                    decoders=decoders,
                    decoders_mean_deltas=decoders_mean_deltas,
                )
                lfc_arrays.append(pred_lfc)
            mean_lfc = np.mean(np.stack(lfc_arrays, axis=0), axis=0)
            crispr_s2[gene] = {lfc_genes[i]: float(mean_lfc[i]) for i in range(len(lfc_genes))}

        combo_drug_s1: dict[tuple[str, float], dict[str, dict[str, float]]] = {}
        combo_drug_s2: dict[tuple[str, float], dict[str, dict[str, float]]] = {}
        pooled_profiles_s1: dict[str, dict[str, float]] = {}
        pooled_profiles_s2: dict[str, dict[str, float]] = {}

        for branch in ("tahoe_renorm", "sciplex_renorm"):
            branch_vocab = vocab_by_branch[branch]
            for conc in (0.5, 1.0):
                combo_key = f"{branch}__{conc:g}uM"
                drug_s1_map: dict[str, dict[str, float]] = {}
                drug_s2_map: dict[str, dict[str, float]] = {}
                for drug in PILOT_DRUGS:
                    recs = [
                        r
                        for r in sorted(
                            grouped.get((branch, conc, drug.name), []),
                            key=lambda x: int(x["cell_idx"]),
                        )
                        if int(r["cell_idx"]) in (0, 1, 2)
                    ]
                    if not recs:
                        continue
                    parsed_reps = [
                        parse_stage1_genes(str(r.get("raw_text") or ""), branch_vocab)
                        for r in recs
                    ]
                    w_bar, _pi = aggregate_stage1_consensus(parsed_reps)
                    drug_s1_map[drug.name] = w_bar
                    pooled_profiles_s1[f"{combo_key}::{drug.name}"] = w_bar

                    lfc_arrays = []
                    lfc_genes = []
                    for r in recs:
                        lfc_genes, pred_lfc = _reconstruct_branch_stage2_lfc(
                            branch=branch,
                            cell_idx=int(r["cell_idx"]),
                            raw_text=str(r.get("raw_text") or ""),
                            controls_all=controls_all,
                            decoders=decoders,
                            decoders_mean_deltas=decoders_mean_deltas,
                        )
                        lfc_arrays.append(pred_lfc)
                    mean_lfc = np.mean(np.stack(lfc_arrays, axis=0), axis=0)
                    lfc_dict = {lfc_genes[i]: float(mean_lfc[i]) for i in range(len(lfc_genes))}
                    drug_s2_map[drug.name] = lfc_dict
                    pooled_profiles_s2[f"{combo_key}::{drug.name}"] = lfc_dict

                if drug_s1_map:
                    combo_drug_s1[(branch, conc)] = drug_s1_map
                    combo_drug_s2[(branch, conc)] = drug_s2_map

        # Pooled Szalai standardization across ALL (branch, conc, drug) profiles.
        pooled_szalai_s1 = compute_pooled_szalai_scores(pooled_profiles_s1)
        pooled_szalai_s2 = compute_pooled_szalai_scores(pooled_profiles_s2)

        combo_summaries: dict[str, dict[str, Any]] = {}
        if all(g in crispr_s1 for g in GATE2_CRISPR_GENES):
            for (branch, conc), drug_s1_map in combo_drug_s1.items():
                if not all(d in drug_s1_map for d in GATE2_POSITIVE_PAIRS.values()):
                    continue
                combo_key = f"{branch}__{conc:g}uM"
                combo_szalai = {
                    drug_name: pooled_szalai_s1[f"{combo_key}::{drug_name}"]
                    for drug_name in drug_s1_map
                }
                has_all_crispr_s2 = all(g in crispr_s2 for g in GATE2_CRISPR_GENES)
                combo_summaries[combo_key] = evaluate_gate2_combo(
                    crispr_s1,
                    drug_s1_map,
                    branch=branch,
                    concentration_um=conc,
                    crispr_stage2=crispr_s2 if has_all_crispr_s2 else None,
                    drug_stage2_15=combo_drug_s2.get((branch, conc)),
                    pooled_szalai_for_combo=combo_szalai,
                )

        k562_sign_audit = audit_k562_decoder_signs(
            k562_crispr_records,
            controls_all["k562"],
            decoders["k562"],
            decoders_mean_deltas["k562"],
        )

        report["gate2"] = {
            "combos": combo_summaries,
            "decision": select_gate2_winner(combo_summaries) if combo_summaries else None,
            "pooled_szalai_stage1_n_profiles": len(pooled_szalai_s1),
            "pooled_szalai_stage2_n_profiles": len(pooled_szalai_s2),
            "k562_stage2_sign_audit": k562_sign_audit,
        }

        # --- Gate 3: token length distribution & 10-replicate stability ---
        gate3_targets: list[tuple[str, float | None, str]] = [
            ("tahoe_renorm", 0.5, "Imatinib"),
            ("tahoe_renorm", 0.5, "Vorinostat"),
            ("k562_crispr", None, "ABL1"),
            ("k562_crispr", None, "HDAC1"),
            ("tahoe_native", 0.5, "Imatinib"),
            ("tahoe_native", 0.5, "Erlotinib"),
        ]
        stability_by_pert: dict[str, dict[str, Any]] = {}
        for branch, conc, pert in gate3_targets:
            recs = sorted(
                grouped.get((branch, conc, pert), []),
                key=lambda x: int(x["cell_idx"]),
            )
            if len(recs) < 6:
                continue
            branch_vocab = vocab_by_branch[branch]
            rep_lists = [
                parse_stage1_genes(str(r.get("raw_text") or ""), branch_vocab) for r in recs
            ]
            label = f"{branch}__{pert}" + (f"__{conc:g}uM" if conc is not None else "")
            stability_by_pert[label] = evaluate_gate3_stability(rep_lists)

        # Truncation sensitivity ablation (BPE caps vs uncapped 8192).
        truncation_sensitivity: dict[str, dict[str, float]] = {}
        if valid_records:
            full_stage1_cache: list[tuple[dict[str, float], list[str], str, set[str]]] = []
            for rec in valid_records:
                br = str(rec["branch"])
                b_vocab = vocab_by_branch.get(br, union_vocab)
                raw_text = str(rec.get("raw_text") or "")
                up_f, dn_f = parse_stage1_genes(raw_text, b_vocab)
                w_f = stage1_to_weighted_vector(up_f, dn_f)
                toks_f = consensus_to_ranked_signed_tokens(w_f)
                full_stage1_cache.append((w_f, toks_f, raw_text, b_vocab))
            for bpe_cap in (1024, 2048, 3072, 4096):
                word_cap = bpe_cap // 2
                rbos50: list[float] = []
                jacs150: list[float] = []
                pears: list[float] = []
                for w_f, toks_f, raw_text, b_vocab in full_stage1_cache:
                    trunc_text = " ".join(raw_text.split()[:word_cap])
                    up_t, dn_t = parse_stage1_genes(trunc_text, b_vocab)
                    w_t = stage1_to_weighted_vector(up_t, dn_t)
                    toks_t = consensus_to_ranked_signed_tokens(w_t)
                    rbos50.append(rank_biased_overlap(toks_t, toks_f, p=0.9, depth=50))
                    jacs150.append(signed_jaccard(toks_t, toks_f, top_k=150))
                    pears.append(consensus_pearson_spearman(w_t, w_f)["pearson"])
                truncation_sensitivity[str(bpe_cap)] = {
                    "word_cap": float(word_cap),
                    "top50_rbo_09_mean": float(np.mean(rbos50)),
                    "top50_rbo_09_min": float(np.min(rbos50)),
                    "top150_jaccard_mean": float(np.mean(jacs150)),
                    "w_bar_pearson_mean": float(np.mean(pears)),
                }

        overall_len_stats = (
            compute_max_new_tokens_recommendation(token_counts_all) if token_counts_all else None
        )
        eos_only_stats = (
            compute_max_new_tokens_recommendation(token_counts_eos_only)
            if token_counts_eos_only
            else None
        )
        max_new_tokens_decision: dict[str, Any] | None = None
        if overall_len_stats is not None:
            right_censored = overall_len_stats["n_hit_pilot_cap"] > 0 and (
                overall_len_stats["p99"] >= PILOT_MAX_NEW_TOKENS
            )
            if right_censored and "4096" in truncation_sensitivity:
                rec_cap = 4096
                cap_4096 = truncation_sensitivity["4096"]
                cap_rationale = (
                    f"Right-censored at pilot cap {PILOT_MAX_NEW_TOKENS} "
                    f"({overall_len_stats['n_hit_pilot_cap']}/{overall_len_stats['n_samples']} "
                    "sequences entered tail repetition loops); naive ceil(P99*1.25)=10240 exceeds "
                    "the model's 8192 limit. Recommended max_new_tokens=4096 preserves "
                    f"Top-50 RBO={cap_4096['top50_rbo_09_mean']:.4f}, "
                    f"Top-150 Jaccard={cap_4096['top150_jaccard_mean']:.4f}, and "
                    f"w_bar Pearson={cap_4096['w_bar_pearson_mean']:.4f} while halving tail-loop "
                    "GPU compute."
                )
            else:
                rec_cap = min(
                    PILOT_MAX_NEW_TOKENS, int(overall_len_stats["recommended_max_new_tokens"])
                )
                cap_rationale = (
                    f"Uncensored P99={overall_len_stats['p99']:.1f}; recommended "
                    f"max_new_tokens={rec_cap} (ceil(P99*1.25) rounded to 256, <= 8192)."
                )
            max_new_tokens_decision = {
                "right_censored_at_pilot_cap": bool(right_censored),
                "recommended_max_new_tokens": int(rec_cap),
                "rationale": cap_rationale,
            }

        cap_unique_ratios: list[float] = []
        total_g23_gen_tokens = 0
        total_g23_wall_sec = 0.0
        for rec in valid_records:
            tok_c = int(rec.get("n_generated_tokens") or 0)
            total_g23_gen_tokens += tok_c
            total_g23_wall_sec += float(rec.get("latency_sec") or 0.0)
            if str(rec.get("finish_reason") or "") == "length" or tok_c >= PILOT_MAX_NEW_TOKENS:
                words = str(rec.get("raw_text") or "").split()
                if words:
                    cap_unique_ratios.append(len(set(words)) / len(words))

        tail_repetition_audit = {
            "n_capped_sequences": len(cap_unique_ratios),
            "unique_word_ratio_mean": (
                float(np.mean(cap_unique_ratios)) if cap_unique_ratios else 0.0
            ),
            "unique_word_ratio_min": (
                float(np.min(cap_unique_ratios)) if cap_unique_ratios else 0.0
            ),
            "unique_word_ratio_max": (
                float(np.max(cap_unique_ratios)) if cap_unique_ratios else 0.0
            ),
        }
        gate2_3_runtime_summary = {
            "n_records": len(g23_records),
            "n_valid_records": len(valid_records),
            "n_errors": len(g23_records) - len(valid_records),
            "total_generated_tokens": total_g23_gen_tokens,
            "generation_wall_time_s": total_g23_wall_sec,
            "effective_tokens_per_s": (
                total_g23_gen_tokens / total_g23_wall_sec if total_g23_wall_sec > 0.0 else 0.0
            ),
            "effective_perturbations_per_min": (
                len(valid_records) / (total_g23_wall_sec / 60.0)
                if total_g23_wall_sec > 0.0
                else 0.0
            ),
        }

        report["gate3"] = {
            "gate2_3_runtime_summary": gate2_3_runtime_summary,
            "token_lengths_overall": overall_len_stats,
            "token_lengths_by_branch": {
                br: compute_max_new_tokens_recommendation(counts)
                for br, counts in sorted(token_counts_by_branch.items())
                if counts
            },
            "token_lengths_eos_only": eos_only_stats,
            "token_lengths_eos_only_by_branch": {
                br: compute_max_new_tokens_recommendation(counts)
                for br, counts in sorted(token_counts_eos_by_branch.items())
                if counts
            },
            "tail_repetition_audit": tail_repetition_audit,
            "truncation_sensitivity": truncation_sensitivity,
            "max_new_tokens_decision": max_new_tokens_decision,
            "stability_by_perturbation": stability_by_pert,
            "n_repeats_decision": summarize_gate3_n_repeats(stability_by_pert),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for both offline CPU analysis and Modal orchestration."""
    parser = argparse.ArgumentParser(
        description="PhenoCel S1B smoke test and Gates 1/2/3 calibration harness.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "cache-weights", "gate1", "gate2-3", "analyze"),
        default="analyze",
        help="Execution stage (use 'analyze' for 100%% offline CPU analysis).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_LOCAL_CACHE_DIR,
        help="Local cache directory holding gate1_results.json and gate2_3_results.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_BENCHMARK_OUTPUT,
        help="Output path for the structured Gate 1/2/3 JSON report.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional local directory containing CellGemma controls/decoders/kg_sentences.",
    )
    parser.add_argument(
        "--engines",
        type=str,
        default="transformers,vllm,sglang",
        help="Comma-separated serving engines for Gate 1 GPU execution.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="L40S",
        help="Modal GPU tier for GPU stages.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing checkpoint entries in Modal/local cache.",
    )
    return parser.parse_args(argv)


# === MODAL INFRASTRUCTURE & GPU RUNNERS (added by phenocel-inference-gpu) ===

HF_CACHE_VOLUME_NAME: Final[str] = "phenocel-hf-cache"
STAGING_VOLUME_NAME: Final[str] = "phenocel-index-staging"
HF_CACHE_MOUNT_PATH: Final[str] = "/cache/hf"
MODEL_LOCAL_DIR: Final[str] = "/cache/hf/cellgemma-e4b"
STAGING_MOUNT_PATH: Final[str] = "/staging"
STAGING_S1B_SUBDIR: Final[str] = "s1b"
GATE1_STAGING_RELPATH: Final[str] = "s1b/gate1_results.json"
GATE2_3_STAGING_RELPATH: Final[str] = "s1b/gate2_3_results.jsonl"
DEFAULT_CHECKPOINT_CHUNK_SIZE: Final[int] = 32
SUPPORTED_ENGINES: Final[tuple[str, ...]] = ("transformers", "vllm", "sglang")

CACHE_ALLOW_PATTERNS: Final[tuple[str, ...]] = (
    "*.safetensors",
    "*.json",
    "tokenizer*",
    "README.md",
    "controls_sample.json",
    "kg_sentences.json",
    "decoders/tahoe/*",
    "decoders/k562/*",
    "decoders/sciplex/*",
)


def validate_pretokenized_ids(
    input_ids: Sequence[int],
    bos_token_id: int | None,
) -> list[int]:
    """Verify single-BOS invariant after ``tokenizer.encode(..., add_special_tokens=False)``.

    Guarantees that the Gemma 4 non-conversational turn wrapper produced exactly
    one leading ``<bos>`` token and NO accidental double-``<bos>``.
    """
    if bos_token_id is None or isinstance(bos_token_id, bool) or bos_token_id < 0:
        raise ValueError(f"Invalid bos_token_id={bos_token_id!r}; expected non-negative int")
    ids = [int(tok) for tok in input_ids]
    if len(ids) < 2:
        raise ValueError(f"Pre-tokenized prompt must contain at least 2 tokens (got {len(ids)})")
    if ids[0] != bos_token_id:
        raise ValueError(
            f"Pre-tokenized prompt must begin with bos_token_id={bos_token_id} (got {ids[0]})"
        )
    if ids[1] == bos_token_id:
        raise ValueError(
            f"Double <bos> detected in pre-tokenized prompt: first two tokens are "
            f"[{ids[0]}, {ids[1]}] (bos_token_id={bos_token_id})"
        )
    return ids


def build_left_padded_batch(
    token_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Left-pad pre-tokenized ID lists and build matching binary attention masks."""
    if not token_id_lists:
        raise ValueError("token_id_lists must be non-empty")
    max_len = max(len(seq) for seq in token_id_lists)
    if max_len <= 0:
        raise ValueError("All sequences in token_id_lists are empty")

    padded_ids: list[list[int]] = []
    attention_masks: list[list[int]] = []
    for seq in token_id_lists:
        seq_list = [int(tok) for tok in seq]
        pad_len = max_len - len(seq_list)
        padded_ids.append([int(pad_token_id)] * pad_len + seq_list)
        attention_masks.append([0] * pad_len + [1] * len(seq_list))
    return padded_ids, attention_masks


def trim_generated_token_ids(
    gen_ids: Sequence[int],
    *,
    stop_token_ids: AbstractSet[int],
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[list[int], int, str]:
    """Strip trailing stop/pad tokens from batched ``transformers`` generation slices.

    Returns ``(decode_ids, generated_token_count, finish_reason)`` where:
    - ``decode_ids`` excludes the stop token and any subsequent batch-padding tokens.
    - ``generated_token_count`` counts the exact non-pad tokens generated up to
      and including the stop token (when hit), matching vLLM/SGLang accounting.
    - ``finish_reason`` is ``"eos_or_eot"`` if a stop token was reached, else
      ``"length"`` when ``generated_token_count >= max_new_tokens``.
    """
    ids = [int(tok) for tok in gen_ids]
    for idx, tok in enumerate(ids):
        if tok in stop_token_ids:
            return ids[:idx], idx + 1, "eos_or_eot"

    trimmed = list(ids)
    if pad_token_id is not None:
        while trimmed and trimmed[-1] == pad_token_id:
            trimmed.pop()

    gen_count = len(trimmed)
    finish_reason = "length" if gen_count >= max_new_tokens else "eos_or_eot"
    return trimmed, gen_count, finish_reason


def iter_chunks(items: Sequence[Any], chunk_size: int) -> list[list[Any]]:
    """Split a sequence into deterministic contiguous chunks of size ``chunk_size``."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
    return [list(items[i : i + chunk_size]) for i in range(0, len(items), chunk_size)]


def load_completed_prompt_hashes(jsonl_path: Path) -> set[str]:
    """Return ``prompt_sha256`` keys that already succeeded in a JSONL checkpoint."""
    if not jsonl_path.exists():
        return set()
    completed: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        sha = rec.get("prompt_sha256")
        if isinstance(sha, str) and sha and not rec.get("error"):
            completed.add(sha)
    return completed


def filter_pending_tasks(
    tasks: Sequence[Mapping[str, Any]],
    completed_sha256: AbstractSet[str],
) -> list[dict[str, Any]]:
    """Filter tasks to those whose ``prompt_sha256`` is not yet completed."""
    return [dict(t) for t in tasks if str(t.get("prompt_sha256") or "") not in completed_sha256]


def normalize_modal_stage(stage: str) -> str:
    """Normalize CLI stage aliases (e.g. ``cache-weights`` -> ``cache``)."""
    cleaned = stage.strip().lower().replace("-", "_")
    aliases = {
        "cache": "cache",
        "cache_weights": "cache",
        "gate1": "gate1",
        "gate2_3": "gate2_3",
        "analyze": "analyze",
        "all": "all",
    }
    if cleaned not in aliases:
        raise ValueError(
            f"Unsupported stage {stage!r}; expected one of 'cache', 'gate1', 'gate2_3', 'analyze'"
        )
    return aliases[cleaned]


def parse_engine_list(engines: str) -> list[str]:
    """Parse and validate a comma-separated list of Gate 1 serving engines."""
    parsed: list[str] = []
    for raw in engines.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported engine {name!r}; expected subset of {SUPPORTED_ENGINES}"
            )
        if name not in parsed:
            parsed.append(name)
    if not parsed:
        raise ValueError("At least one engine must be specified for Gate 1")
    return parsed


def is_hf_rate_limit_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a Hugging Face HTTP 429 rate limit."""
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc)
    return "429" in msg or "Too Many Requests" in msg


def _pretokenize_tasks(
    tasks: Sequence[Mapping[str, Any]],
    tokenizer: Any,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Pre-tokenize all ``turn_prompt`` strings ONCE with ``add_special_tokens=False``."""
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    if isinstance(eot_id, list):
        eot_id = eot_id[0] if eot_id else None
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    stop_token_ids: list[int] = []
    for tid in (eos_id, eot_id):
        if isinstance(tid, int) and tid >= 0 and tid not in stop_token_ids:
            stop_token_ids.append(tid)
    if not stop_token_ids:
        raise RuntimeError(
            f"Failed to resolve stop token IDs (eos_token_id={eos_id!r}, eot_id={eot_id!r})"
        )

    all_input_ids: list[list[int]] = []
    for task in tasks:
        raw_ids = tokenizer.encode(str(task["turn_prompt"]), add_special_tokens=False)
        all_input_ids.append(validate_pretokenized_ids(raw_ids, bos_id))

    tokenizer_info = {
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "eos_token_id": int(eos_id) if eos_id is not None else None,
        "eot_token_id": int(eot_id) if isinstance(eot_id, int) else None,
        "pad_token_id": int(pad_id),
        "stop_token_ids": stop_token_ids,
    }
    return all_input_ids, tokenizer_info


def _build_generation_record(
    task: Mapping[str, Any],
    *,
    engine_name: str,
    gpu_name: str,
    prompt_token_count: int,
    raw_text: str,
    generated_token_count: int,
    finish_reason: str,
    latency_sec: float,
    error: str | None = None,
) -> dict[str, Any]:
    """Build a schema-compliant generation record consumed by ``run_cpu_analysis``."""
    return {
        "task_id": task.get("task_id"),
        "group": task.get("group"),
        "tags": task.get("tags", []),
        "branch": task.get("branch"),
        "context_id": task.get("context_id"),
        "decoder_name": task.get("decoder_name"),
        "perturbation_name": task.get("perturbation_name"),
        "modality": task.get("modality"),
        "concentration_um": task.get("concentration_um"),
        "cell_idx": task.get("cell_idx"),
        "seed": task.get("seed"),
        "prompt_sha256": task.get("prompt_sha256"),
        "engine": engine_name,
        "gpu_name": gpu_name,
        "prompt_token_count": int(prompt_token_count),
        "n_generated_tokens": int(generated_token_count),
        "generated_token_count": int(generated_token_count),
        "finish_reason": finish_reason,
        "raw_text": raw_text,
        "latency_sec": float(latency_sec),
        "error": error,
    }


def _append_jsonl_checkpoint(
    jsonl_path: Path,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Append JSONL checkpoint records safely to disk."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()


def _normalize_finish_reason(raw_reason: Any) -> str:
    """Normalize vLLM/SGLang/transformers finish reasons into consistent labels."""
    if isinstance(raw_reason, Mapping):
        raw_reason = raw_reason.get("type", "unknown")
    val = str(raw_reason or "unknown").lower()
    if val in {"stop", "eos", "eot", "eos_or_eot", "matched"}:
        return "eos_or_eot"
    if val in {"length", "max_tokens", "max_new_tokens"}:
        return "length"
    return val


def _query_gpu_name_no_cuda_init() -> str:
    """Query GPU model name via ``nvidia-smi`` without initializing CUDA in parent."""
    import subprocess

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=10,
        )
        first_line = next((line.strip() for line in out.splitlines() if line.strip()), "")
        return first_line or "unknown-gpu"
    except Exception:
        return "unknown-gpu"


try:
    import modal as _modal
except ImportError:
    _modal = None

modal: Any = _modal

if modal is not None:
    _HF_CONTAINER_ENV: dict[str, str] = {
        "HF_HOME": HF_CACHE_MOUNT_PATH,
        "HF_HUB_CACHE": f"{HF_CACHE_MOUNT_PATH}/hub",
        "HF_XET_CACHE": f"{HF_CACHE_MOUNT_PATH}/xet",
    }

    hf_cache_vol = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)
    staging_vol = modal.Volume.from_name(STAGING_VOLUME_NAME, create_if_missing=True)

    # Top-level coordinator App: ZERO heavy GPU images attached, ONLY local_entrypoint.
    app = modal.App("phenocel-s1b-smoke")

    # Four strictly isolated Apps so image builds or failures in one engine NEVER
    # block or abort any other stage/engine.
    cache_app = modal.App("phenocel-s1b-cache")
    transformers_app = modal.App("phenocel-s1b-transformers")
    vllm_app = modal.App("phenocel-s1b-vllm")
    sglang_app = modal.App("phenocel-s1b-sglang")

    cache_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface-hub==2.5.0", "hf-transfer", "numpy")
        .env(_HF_CONTAINER_ENV)
    )

    transformers_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch==2.15.0",
            "transformers==5.25.0",
            "accelerate==1.16.0",
            "safetensors==0.8.0",
            "huggingface-hub==2.5.0",
        )
        .env(_HF_CONTAINER_ENV)
    )

    vllm_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "vllm==0.34.0",
            "transformers==5.22.2",
            "huggingface-hub==2.5.0",
        )
        .env(_HF_CONTAINER_ENV)
    )

    sglang_image = (
        modal.Image.from_registry(
            "nvidia/cuda:13.0.0-devel-ubuntu22.04",
            add_python="3.12",
        )
        .pip_install(
            "torch==2.14.1",
            "transformers==5.19.0",
            "flashinfer_python[cu13]==0.7.4",
            "sglang==1.0.0",
        )
        .env(_HF_CONTAINER_ENV)
    )

    # -----------------------------------------------------------------------
    # Stage: cache (CPU-only, 0 GPU seconds, anonymous HF download)
    # -----------------------------------------------------------------------

    @cache_app.function(
        image=cache_image,
        cpu=4.0,
        memory=8192,
        timeout=1800,
        volumes={HF_CACHE_MOUNT_PATH: hf_cache_vol},
    )
    def cache_model_weights() -> dict[str, Any]:
        """Download pinned ``google/cellgemma-e4b`` weights & metadata into Modal Volume."""
        import time

        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError

        t0 = time.perf_counter()
        target_dir = Path(MODEL_LOCAL_DIR)
        target_dir.mkdir(parents=True, exist_ok=True)

        try:
            snapshot_download(
                repo_id=MODEL_ID,
                revision=MODEL_REVISION,
                local_dir=str(target_dir),
                allow_patterns=list(CACHE_ALLOW_PATTERNS),
            )
        except HfHubHTTPError as exc:
            if is_hf_rate_limit_error(exc):
                raise RuntimeError(
                    f"Hugging Face HTTP 429 rate limit encountered while anonymously "
                    f"downloading {MODEL_ID}@{MODEL_REVISION}. Aborting immediately: {exc}"
                ) from exc
            raise
        except Exception as exc:
            if is_hf_rate_limit_error(exc):
                raise RuntimeError(
                    f"Hugging Face HTTP 429 rate limit encountered while anonymously "
                    f"downloading {MODEL_ID}@{MODEL_REVISION}. Aborting immediately: {exc}"
                ) from exc
            raise

        required_files = [
            "config.json",
            "controls_sample.json",
            "kg_sentences.json",
            "decoders/tahoe/model.safetensors",
            "decoders/k562/model.safetensors",
            "decoders/sciplex/model.safetensors",
        ]
        missing = [rel for rel in required_files if not (target_dir / rel).exists()]
        root_shards = sorted(target_dir.glob("*.safetensors"))
        if missing or not root_shards:
            raise RuntimeError(
                f"Incomplete cache in {MODEL_LOCAL_DIR}: missing={missing}, "
                f"root_safetensors_shards={len(root_shards)}"
            )

        hf_cache_vol.commit()

        all_files = [p for p in target_dir.rglob("*") if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in all_files)
        elapsed_s = time.perf_counter() - t0
        return {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "local_dir": str(target_dir),
            "n_files": len(all_files),
            "n_root_shards": len(root_shards),
            "total_size_gb": round(total_bytes / (1024.0**3), 3),
            "elapsed_s": round(elapsed_s, 2),
        }

    # -----------------------------------------------------------------------
    # Engine 1: batched transformers (bf16, sdpa)
    # -----------------------------------------------------------------------

    @transformers_app.function(
        image=transformers_image,
        gpu="L40S",
        timeout=3600,
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    def run_transformers_inference(
        tasks: list[dict[str, Any]],
        *,
        batch_size: int = 8,
        stage_mode: str = "gate1",
        resume: bool = True,
        checkpoint_every: int = DEFAULT_CHECKPOINT_CHUNK_SIZE,
    ) -> dict[str, Any]:
        """Run batched ``transformers`` (bf16, sdpa) inference on pre-tokenized prompts."""
        import time

        import accelerate
        import safetensors
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(MODEL_LOCAL_DIR)
        if not (model_dir / "config.json").exists():
            raise RuntimeError(
                f"Model weights not found at {MODEL_LOCAL_DIR}. "
                "Run `--stage cache` first to populate phenocel-hf-cache."
            )

        staging_vol.reload()
        checkpoint_path = Path(STAGING_MOUNT_PATH) / GATE2_3_STAGING_RELPATH
        skipped_resumed = 0
        if stage_mode == "gate2_3":
            if resume:
                done_hashes = load_completed_prompt_hashes(checkpoint_path)
                pending_tasks = filter_pending_tasks(tasks, done_hashes)
                skipped_resumed = len(tasks) - len(pending_tasks)
            else:
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                    staging_vol.commit()
                pending_tasks = list(tasks)
        else:
            pending_tasks = list(tasks)

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        pkg_versions = {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "accelerate": str(accelerate.__version__),
            "safetensors": str(safetensors.__version__),
        }

        if not pending_tasks:
            return {
                "engine": "transformers",
                "status": "ok",
                "error": None,
                "gpu_name": gpu_name,
                "package_versions": pkg_versions,
                "tokenizer_info": None,
                "model_load_time_s": 0.0,
                "generation_wall_time_s": 0.0,
                "wall_time_sec": 0.0,
                "total_generated_tokens": 0,
                "tokens_per_s": 0.0,
                "perturbations_per_min": 0.0,
                "batch_size": batch_size,
                "skipped_resumed": skipped_resumed,
                "completed_this_run": 0,
                "errors_this_run": 0,
                "records": [],
            }

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        tokenizer.padding_side = "left"
        all_input_ids, tok_info = _pretokenize_tasks(pending_tasks, tokenizer)
        pad_token_id = int(tok_info["pad_token_id"])
        stop_token_ids: list[int] = list(tok_info["stop_token_ids"])
        stop_set = set(stop_token_ids)

        torch.cuda.synchronize()
        t_load_start = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda",
            local_files_only=True,
        )
        model.eval()
        torch.cuda.synchronize()
        model_load_time_s = time.perf_counter() - t_load_start

        def _generate_mini_batch(
            mb_tasks: list[dict[str, Any]],
            mb_ids: list[list[int]],
        ) -> tuple[list[dict[str, Any]], float]:
            padded_ids, attn_mask = build_left_padded_batch(mb_ids, pad_token_id)
            prompt_padded_len = len(padded_ids[0])
            mb_max_new = max(int(t.get("max_new_tokens", PILOT_MAX_NEW_TOKENS)) for t in mb_tasks)
            mb_seed = int(mb_tasks[0].get("seed", GATE1_SEED))

            input_ids_t = torch.tensor(padded_ids, dtype=torch.long, device="cuda")
            attention_mask_t = torch.tensor(attn_mask, dtype=torch.long, device="cuda")

            torch.manual_seed(mb_seed)
            torch.cuda.manual_seed_all(mb_seed)
            torch.cuda.synchronize()
            t_gen0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids=input_ids_t,
                    attention_mask=attention_mask_t,
                    max_new_tokens=mb_max_new,
                    do_sample=True,
                    temperature=SAMPLING_TEMPERATURE,
                    top_p=SAMPLING_TOP_P,
                    top_k=SAMPLING_TOP_K,
                    pad_token_id=pad_token_id,
                    eos_token_id=stop_token_ids,
                )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t_gen0

            per_item_lat = elapsed / max(1, len(mb_tasks))
            mb_records: list[dict[str, Any]] = []
            for idx, (task, orig_ids) in enumerate(zip(mb_tasks, mb_ids, strict=True)):
                gen_slice = out_ids[idx, prompt_padded_len:].tolist()
                decode_ids, gen_count, finish_reason = trim_generated_token_ids(
                    gen_slice,
                    stop_token_ids=stop_set,
                    pad_token_id=pad_token_id,
                    max_new_tokens=mb_max_new,
                )
                raw_text = tokenizer.decode(decode_ids, skip_special_tokens=True).strip()
                mb_records.append(
                    _build_generation_record(
                        task,
                        engine_name="transformers",
                        gpu_name=gpu_name,
                        prompt_token_count=len(orig_ids),
                        raw_text=raw_text,
                        generated_token_count=gen_count,
                        finish_reason=finish_reason,
                        latency_sec=per_item_lat,
                        error=None,
                    )
                )
            del input_ids_t, attention_mask_t, out_ids
            return mb_records, elapsed

        eff_batch_size = max(1, int(batch_size))
        chunk_size = max(eff_batch_size, int(checkpoint_every))
        indexed_pairs = list(zip(pending_tasks, all_input_ids, strict=True))

        all_records: list[dict[str, Any]] = []
        generation_wall_time_s = 0.0
        total_generated_tokens = 0
        errors_this_run = 0

        for chunk in iter_chunks(indexed_pairs, chunk_size):
            chunk_records: list[dict[str, Any]] = []
            for mb in iter_chunks(chunk, eff_batch_size):
                mb_tasks = [pair[0] for pair in mb]
                mb_ids = [pair[1] for pair in mb]
                try:
                    mb_recs, mb_elapsed = _generate_mini_batch(mb_tasks, mb_ids)
                    generation_wall_time_s += mb_elapsed
                    chunk_records.extend(mb_recs)
                except Exception as batch_exc:
                    torch.cuda.empty_cache()
                    if len(mb_tasks) == 1:
                        errors_this_run += 1
                        chunk_records.append(
                            _build_generation_record(
                                mb_tasks[0],
                                engine_name="transformers",
                                gpu_name=gpu_name,
                                prompt_token_count=len(mb_ids[0]),
                                raw_text="",
                                generated_token_count=0,
                                finish_reason="error",
                                latency_sec=0.0,
                                error=f"{type(batch_exc).__name__}: {batch_exc}",
                            )
                        )
                    else:
                        # Isolate failing item by falling back to batch_size=1.
                        for single_task, single_ids in zip(mb_tasks, mb_ids, strict=True):
                            try:
                                s_recs, s_elapsed = _generate_mini_batch(
                                    [single_task], [single_ids]
                                )
                                generation_wall_time_s += s_elapsed
                                chunk_records.extend(s_recs)
                            except Exception as item_exc:
                                torch.cuda.empty_cache()
                                errors_this_run += 1
                                chunk_records.append(
                                    _build_generation_record(
                                        single_task,
                                        engine_name="transformers",
                                        gpu_name=gpu_name,
                                        prompt_token_count=len(single_ids),
                                        raw_text="",
                                        generated_token_count=0,
                                        finish_reason="error",
                                        latency_sec=0.0,
                                        error=f"{type(item_exc).__name__}: {item_exc}",
                                    )
                                )

            for rec in chunk_records:
                total_generated_tokens += int(rec["generated_token_count"])
            if stage_mode == "gate2_3":
                _append_jsonl_checkpoint(checkpoint_path, chunk_records)
                staging_vol.commit()
            all_records.extend(chunk_records)

        n_completed = len(all_records)
        tok_per_s = (
            total_generated_tokens / generation_wall_time_s if generation_wall_time_s > 0.0 else 0.0
        )
        perts_per_min = (
            n_completed / (generation_wall_time_s / 60.0) if generation_wall_time_s > 0.0 else 0.0
        )

        return dict(
            json.loads(
                json.dumps(
                    {
                        "engine": "transformers",
                        "status": "ok",
                        "error": None,
                        "gpu_name": str(gpu_name),
                        "package_versions": pkg_versions,
                        "tokenizer_info": tok_info,
                        "model_load_time_s": float(model_load_time_s),
                        "generation_wall_time_s": float(generation_wall_time_s),
                        "wall_time_sec": float(generation_wall_time_s),
                        "total_generated_tokens": int(total_generated_tokens),
                        "tokens_per_s": float(tok_per_s),
                        "perturbations_per_min": float(perts_per_min),
                        "batch_size": eff_batch_size,
                        "skipped_resumed": skipped_resumed,
                        "completed_this_run": n_completed,
                        "errors_this_run": errors_this_run,
                        "records": all_records if stage_mode == "gate1" else [],
                    }
                )
            )
        )

    # -----------------------------------------------------------------------
    # Engine 2: vLLM (isolated image & App)
    # -----------------------------------------------------------------------

    @vllm_app.function(
        image=vllm_image,
        gpu="L40S",
        timeout=3600,
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    def run_vllm_inference(
        tasks: list[dict[str, Any]],
        *,
        batch_size: int = 8,
        stage_mode: str = "gate1",
        resume: bool = True,
        checkpoint_every: int = DEFAULT_CHECKPOINT_CHUNK_SIZE,
    ) -> dict[str, Any]:
        """Run ``vLLM`` inference on pre-tokenized ``prompt_token_ids``."""
        import time

        import torch
        import transformers
        import vllm
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        _ = batch_size  # vLLM schedules continuous batches dynamically
        model_dir = Path(MODEL_LOCAL_DIR)
        if not (model_dir / "config.json").exists():
            raise RuntimeError(
                f"Model weights not found at {MODEL_LOCAL_DIR}. "
                "Run `--stage cache` first to populate phenocel-hf-cache."
            )

        staging_vol.reload()
        checkpoint_path = Path(STAGING_MOUNT_PATH) / GATE2_3_STAGING_RELPATH
        skipped_resumed = 0
        if stage_mode == "gate2_3":
            if resume:
                done_hashes = load_completed_prompt_hashes(checkpoint_path)
                pending_tasks = filter_pending_tasks(tasks, done_hashes)
                skipped_resumed = len(tasks) - len(pending_tasks)
            else:
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                    staging_vol.commit()
                pending_tasks = list(tasks)
        else:
            pending_tasks = list(tasks)

        gpu_name = _query_gpu_name_no_cuda_init()
        pkg_versions = {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "vllm": str(vllm.__version__),
        }

        if not pending_tasks:
            return {
                "engine": "vllm",
                "status": "ok",
                "error": None,
                "gpu_name": gpu_name,
                "package_versions": pkg_versions,
                "tokenizer_info": None,
                "model_load_time_s": 0.0,
                "generation_wall_time_s": 0.0,
                "wall_time_sec": 0.0,
                "total_generated_tokens": 0,
                "tokens_per_s": 0.0,
                "perturbations_per_min": 0.0,
                "skipped_resumed": skipped_resumed,
                "completed_this_run": 0,
                "errors_this_run": 0,
                "records": [],
            }

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        all_input_ids, tok_info = _pretokenize_tasks(pending_tasks, tokenizer)
        stop_token_ids: list[int] = list(tok_info["stop_token_ids"])

        def _maybe_sync_cuda() -> None:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()

        enforce_eager_used = False
        cuda_graph_fallback_reason: str | None = None
        t_load_start = time.perf_counter()
        try:
            llm = LLM(
                model=str(model_dir),
                dtype="bfloat16",
                trust_remote_code=False,
                enforce_eager=False,
            )
        except Exception as graph_exc:
            cuda_graph_fallback_reason = f"{type(graph_exc).__name__}: {graph_exc}"
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            enforce_eager_used = True
            t_load_start = time.perf_counter()
            llm = LLM(
                model=str(model_dir),
                dtype="bfloat16",
                trust_remote_code=False,
                enforce_eager=True,
            )
        _maybe_sync_cuda()
        model_load_time_s = time.perf_counter() - t_load_start

        indexed_pairs = list(zip(pending_tasks, all_input_ids, strict=True))
        chunk_size = (
            max(1, int(checkpoint_every)) if stage_mode == "gate2_3" else len(indexed_pairs)
        )

        all_records: list[dict[str, Any]] = []
        generation_wall_time_s = 0.0
        total_generated_tokens = 0
        errors_this_run = 0

        for chunk in iter_chunks(indexed_pairs, chunk_size):
            c_tasks = [pair[0] for pair in chunk]
            c_ids = [pair[1] for pair in chunk]
            prompts = [{"prompt_token_ids": ids} for ids in c_ids]
            sampling_params_list = [
                SamplingParams(
                    temperature=SAMPLING_TEMPERATURE,
                    top_p=SAMPLING_TOP_P,
                    top_k=SAMPLING_TOP_K,
                    max_tokens=int(t.get("max_new_tokens", PILOT_MAX_NEW_TOKENS)),
                    stop_token_ids=stop_token_ids,
                    seed=int(t.get("seed", GATE1_SEED)),
                    skip_special_tokens=True,
                )
                for t in c_tasks
            ]

            chunk_records: list[dict[str, Any]] = []
            try:
                _maybe_sync_cuda()
                t_gen0 = time.perf_counter()
                outputs = llm.generate(prompts, sampling_params_list)
                _maybe_sync_cuda()
                chunk_elapsed = time.perf_counter() - t_gen0
                generation_wall_time_s += chunk_elapsed
                per_item_lat = chunk_elapsed / max(1, len(c_tasks))

                for task, orig_ids, req_out in zip(c_tasks, c_ids, outputs, strict=True):
                    out0 = req_out.outputs[0]
                    raw_text = str(out0.text or "").strip()
                    gen_count = len(out0.token_ids)
                    finish_reason = _normalize_finish_reason(out0.finish_reason)
                    chunk_records.append(
                        _build_generation_record(
                            task,
                            engine_name="vllm",
                            gpu_name=gpu_name,
                            prompt_token_count=len(orig_ids),
                            raw_text=raw_text,
                            generated_token_count=gen_count,
                            finish_reason=finish_reason,
                            latency_sec=per_item_lat,
                            error=None,
                        )
                    )
            except Exception as chunk_exc:
                # Isolate per-task failure cleanly without aborting remaining chunks.
                for task, orig_ids, sp in zip(c_tasks, c_ids, sampling_params_list, strict=True):
                    try:
                        _maybe_sync_cuda()
                        t_s0 = time.perf_counter()
                        s_out = llm.generate([{"prompt_token_ids": orig_ids}], [sp])[0]
                        _maybe_sync_cuda()
                        s_elapsed = time.perf_counter() - t_s0
                        generation_wall_time_s += s_elapsed
                        out0 = s_out.outputs[0]
                        chunk_records.append(
                            _build_generation_record(
                                task,
                                engine_name="vllm",
                                gpu_name=gpu_name,
                                prompt_token_count=len(orig_ids),
                                raw_text=str(out0.text or "").strip(),
                                generated_token_count=len(out0.token_ids),
                                finish_reason=_normalize_finish_reason(out0.finish_reason),
                                latency_sec=s_elapsed,
                                error=None,
                            )
                        )
                    except Exception as item_exc:
                        errors_this_run += 1
                        chunk_records.append(
                            _build_generation_record(
                                task,
                                engine_name="vllm",
                                gpu_name=gpu_name,
                                prompt_token_count=len(orig_ids),
                                raw_text="",
                                generated_token_count=0,
                                finish_reason="error",
                                latency_sec=0.0,
                                error=f"{type(item_exc).__name__}: {item_exc} (chunk: {chunk_exc})",
                            )
                        )

            for rec in chunk_records:
                total_generated_tokens += int(rec["generated_token_count"])
            if stage_mode == "gate2_3":
                _append_jsonl_checkpoint(checkpoint_path, chunk_records)
                staging_vol.commit()
            all_records.extend(chunk_records)

        n_completed = len(all_records)
        tok_per_s = (
            total_generated_tokens / generation_wall_time_s if generation_wall_time_s > 0.0 else 0.0
        )
        perts_per_min = (
            n_completed / (generation_wall_time_s / 60.0) if generation_wall_time_s > 0.0 else 0.0
        )

        return dict(
            json.loads(
                json.dumps(
                    {
                        "engine": "vllm",
                        "status": "ok",
                        "error": None,
                        "gpu_name": str(gpu_name),
                        "package_versions": pkg_versions,
                        "tokenizer_info": tok_info,
                        "enforce_eager": enforce_eager_used,
                        "cuda_graph_fallback_reason": cuda_graph_fallback_reason,
                        "model_load_time_s": float(model_load_time_s),
                        "generation_wall_time_s": float(generation_wall_time_s),
                        "wall_time_sec": float(generation_wall_time_s),
                        "total_generated_tokens": int(total_generated_tokens),
                        "tokens_per_s": float(tok_per_s),
                        "perturbations_per_min": float(perts_per_min),
                        "skipped_resumed": skipped_resumed,
                        "completed_this_run": n_completed,
                        "errors_this_run": errors_this_run,
                        "records": all_records if stage_mode == "gate1" else [],
                    }
                )
            )
        )

    # -----------------------------------------------------------------------
    # Engine 3: SGLang (isolated CUDA 13 image & App)
    # -----------------------------------------------------------------------

    @sglang_app.function(
        image=sglang_image,
        gpu="L40S",
        timeout=3600,
        volumes={
            HF_CACHE_MOUNT_PATH: hf_cache_vol,
            STAGING_MOUNT_PATH: staging_vol,
        },
    )
    def run_sglang_inference(
        tasks: list[dict[str, Any]],
        *,
        batch_size: int = 8,
        stage_mode: str = "gate1",
        resume: bool = True,
        checkpoint_every: int = DEFAULT_CHECKPOINT_CHUNK_SIZE,
    ) -> dict[str, Any]:
        """Run ``SGLang`` inference on pre-tokenized ``input_ids``."""
        import time

        import sglang as sgl
        import torch
        import transformers
        from transformers import AutoTokenizer

        _ = batch_size  # SGLang RadixAttention schedules batches dynamically
        model_dir = Path(MODEL_LOCAL_DIR)
        if not (model_dir / "config.json").exists():
            raise RuntimeError(
                f"Model weights not found at {MODEL_LOCAL_DIR}. "
                "Run `--stage cache` first to populate phenocel-hf-cache."
            )

        staging_vol.reload()
        checkpoint_path = Path(STAGING_MOUNT_PATH) / GATE2_3_STAGING_RELPATH
        skipped_resumed = 0
        if stage_mode == "gate2_3":
            if resume:
                done_hashes = load_completed_prompt_hashes(checkpoint_path)
                pending_tasks = filter_pending_tasks(tasks, done_hashes)
                skipped_resumed = len(tasks) - len(pending_tasks)
            else:
                if checkpoint_path.exists():
                    checkpoint_path.unlink()
                    staging_vol.commit()
                pending_tasks = list(tasks)
        else:
            pending_tasks = list(tasks)

        gpu_name = _query_gpu_name_no_cuda_init()
        pkg_versions = {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "sglang": str(getattr(sgl, "__version__", "unknown")),
        }

        if not pending_tasks:
            return {
                "engine": "sglang",
                "status": "ok",
                "error": None,
                "gpu_name": gpu_name,
                "package_versions": pkg_versions,
                "tokenizer_info": None,
                "model_load_time_s": 0.0,
                "generation_wall_time_s": 0.0,
                "wall_time_sec": 0.0,
                "total_generated_tokens": 0,
                "tokens_per_s": 0.0,
                "perturbations_per_min": 0.0,
                "skipped_resumed": skipped_resumed,
                "completed_this_run": 0,
                "errors_this_run": 0,
                "records": [],
            }

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        all_input_ids, tok_info = _pretokenize_tasks(pending_tasks, tokenizer)
        stop_token_ids: list[int] = list(tok_info["stop_token_ids"])

        def _maybe_sync_cuda() -> None:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()

        t_load_start = time.perf_counter()
        engine = sgl.Engine(model_path=str(model_dir), dtype="bfloat16")
        _maybe_sync_cuda()
        model_load_time_s = time.perf_counter() - t_load_start

        indexed_pairs = list(zip(pending_tasks, all_input_ids, strict=True))
        chunk_size = (
            max(1, int(checkpoint_every)) if stage_mode == "gate2_3" else len(indexed_pairs)
        )

        all_records: list[dict[str, Any]] = []
        generation_wall_time_s = 0.0
        total_generated_tokens = 0
        errors_this_run = 0

        try:
            for chunk in iter_chunks(indexed_pairs, chunk_size):
                c_tasks = [pair[0] for pair in chunk]
                c_ids = [pair[1] for pair in chunk]
                sp_list = [
                    {
                        "temperature": SAMPLING_TEMPERATURE,
                        "top_p": SAMPLING_TOP_P,
                        "top_k": SAMPLING_TOP_K,
                        "max_new_tokens": int(t.get("max_new_tokens", PILOT_MAX_NEW_TOKENS)),
                        "stop_token_ids": stop_token_ids,
                        "skip_special_tokens": True,
                    }
                    for t in c_tasks
                ]

                chunk_records: list[dict[str, Any]] = []
                try:
                    _maybe_sync_cuda()
                    t_gen0 = time.perf_counter()
                    outputs = engine.generate(input_ids=c_ids, sampling_params=sp_list)
                    _maybe_sync_cuda()
                    chunk_elapsed = time.perf_counter() - t_gen0
                    generation_wall_time_s += chunk_elapsed
                    per_item_lat = chunk_elapsed / max(1, len(c_tasks))

                    if isinstance(outputs, Mapping):
                        outputs_list: list[Mapping[str, Any]] = [outputs]
                    else:
                        outputs_list = list(outputs)

                    for task, orig_ids, out in zip(c_tasks, c_ids, outputs_list, strict=True):
                        raw_text = str(out.get("text") or "").strip()
                        meta = out.get("meta_info") or {}
                        gen_count = int(meta.get("completion_tokens") or len(raw_text.split()))
                        finish_reason = _normalize_finish_reason(meta.get("finish_reason"))
                        chunk_records.append(
                            _build_generation_record(
                                task,
                                engine_name="sglang",
                                gpu_name=gpu_name,
                                prompt_token_count=len(orig_ids),
                                raw_text=raw_text,
                                generated_token_count=gen_count,
                                finish_reason=finish_reason,
                                latency_sec=per_item_lat,
                                error=None,
                            )
                        )
                except Exception as chunk_exc:
                    for task, orig_ids, sp in zip(c_tasks, c_ids, sp_list, strict=True):
                        try:
                            _maybe_sync_cuda()
                            t_s0 = time.perf_counter()
                            out = engine.generate(input_ids=orig_ids, sampling_params=sp)
                            _maybe_sync_cuda()
                            s_elapsed = time.perf_counter() - t_s0
                            generation_wall_time_s += s_elapsed
                            raw_text = str(out.get("text") or "").strip()
                            meta = out.get("meta_info") or {}
                            gen_count = int(
                                meta.get("completion_tokens") or len(raw_text.split())
                            )
                            chunk_records.append(
                                _build_generation_record(
                                    task,
                                    engine_name="sglang",
                                    gpu_name=gpu_name,
                                    prompt_token_count=len(orig_ids),
                                    raw_text=raw_text,
                                    generated_token_count=gen_count,
                                    finish_reason=_normalize_finish_reason(
                                        meta.get("finish_reason")
                                    ),
                                    latency_sec=s_elapsed,
                                    error=None,
                                )
                            )
                        except Exception as item_exc:
                            errors_this_run += 1
                            chunk_records.append(
                                _build_generation_record(
                                    task,
                                    engine_name="sglang",
                                    gpu_name=gpu_name,
                                    prompt_token_count=len(orig_ids),
                                    raw_text="",
                                    generated_token_count=0,
                                    finish_reason="error",
                                    latency_sec=0.0,
                                    error=(
                                        f"{type(item_exc).__name__}: {item_exc} "
                                        f"(chunk: {chunk_exc})"
                                    ),
                                )
                            )

                for rec in chunk_records:
                    total_generated_tokens += int(rec["generated_token_count"])
                if stage_mode == "gate2_3":
                    _append_jsonl_checkpoint(checkpoint_path, chunk_records)
                    staging_vol.commit()
                all_records.extend(chunk_records)
        finally:
            engine.shutdown()

        n_completed = len(all_records)
        tok_per_s = (
            total_generated_tokens / generation_wall_time_s if generation_wall_time_s > 0.0 else 0.0
        )
        perts_per_min = (
            n_completed / (generation_wall_time_s / 60.0) if generation_wall_time_s > 0.0 else 0.0
        )

        return dict(
            json.loads(
                json.dumps(
                    {
                        "engine": "sglang",
                        "status": "ok",
                        "error": None,
                        "gpu_name": str(gpu_name),
                        "package_versions": pkg_versions,
                        "tokenizer_info": tok_info,
                        "model_load_time_s": float(model_load_time_s),
                        "generation_wall_time_s": float(generation_wall_time_s),
                        "wall_time_sec": float(generation_wall_time_s),
                        "total_generated_tokens": int(total_generated_tokens),
                        "tokens_per_s": float(tok_per_s),
                        "perturbations_per_min": float(perts_per_min),
                        "skipped_resumed": skipped_resumed,
                        "completed_this_run": n_completed,
                        "errors_this_run": errors_this_run,
                        "records": all_records if stage_mode == "gate1" else [],
                    }
                )
            )
        )

    # -----------------------------------------------------------------------
    # Host helpers: Volume sync + isolated engine dispatch
    # -----------------------------------------------------------------------

    def download_staging_artifacts(
        local_dir: Path,
        rel_paths: Sequence[str] = (GATE1_STAGING_RELPATH, GATE2_3_STAGING_RELPATH),
    ) -> dict[str, Path]:
        """Download staged S1B outputs from ``phenocel-index-staging`` to ``local_dir``."""
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded: dict[str, Path] = {}
        for rel in rel_paths:
            dest = local_dir / Path(rel).name
            try:
                chunks = list(staging_vol.read_file(rel))
            except FileNotFoundError:
                continue
            dest.write_bytes(b"".join(chunks))
            downloaded[rel] = dest
            print(f"[staging] Downloaded {rel} -> {dest} ({dest.stat().st_size:,} bytes)")
        return downloaded

    def _upload_staging_file(local_path: Path, remote_relpath: str) -> None:
        """Upload a local artifact into ``phenocel-index-staging``."""
        remote_target = f"/{remote_relpath.lstrip('/')}"
        with staging_vol.batch_upload(force=True) as batch:
            batch.put_file(str(local_path), remote_target)
        print(f"[staging] Uploaded {local_path} -> {STAGING_VOLUME_NAME}:{remote_target}")

    def _invoke_isolated_engine(
        engine_name: str,
        *,
        tasks: list[dict[str, Any]],
        gpu: str,
        batch_size: int,
        stage_mode: str,
        resume: bool,
    ) -> dict[str, Any]:
        """Run one isolated engine App so build/runtime errors cannot cascade."""
        dispatch: dict[str, tuple[Any, Any]] = {
            "transformers": (transformers_app, run_transformers_inference),
            "vllm": (vllm_app, run_vllm_inference),
            "sglang": (sglang_app, run_sglang_inference),
        }
        if engine_name not in dispatch:
            raise ValueError(
                f"Unsupported engine {engine_name!r}; expected one of {SUPPORTED_ENGINES}"
            )
        sub_app, remote_fn = dispatch[engine_name]
        with sub_app.run():
            callable_fn = remote_fn if gpu == "L40S" else remote_fn.with_options(gpu=gpu)
            result: dict[str, Any] = callable_fn.remote(
                tasks,
                batch_size=batch_size,
                stage_mode=stage_mode,
                resume=resume,
                checkpoint_every=DEFAULT_CHECKPOINT_CHUNK_SIZE,
            )
            return result

    # -----------------------------------------------------------------------
    # Modal CLI Entrypoint (`modal run scripts/smoke_test_modal.py --stage ...`)
    # -----------------------------------------------------------------------

    @app.local_entrypoint()
    def main(
        stage: str = "analyze",
        engine: str = "transformers",
        engines: str = "transformers,vllm,sglang",
        gpu: str = "L40S",
        batch_size: int = 8,
        input_dir: str = ".cache/s1b",
        output: str = "benchmarks/s1b_gates_1_2_3.json",
        artifacts_dir: str = "",
        resume: bool = True,
    ) -> None:
        """Orchestrate staged S1B Modal execution (cache, gate1, gate2_3, analyze)."""
        norm_stage = normalize_modal_stage(stage)
        local_cache_dir = Path(input_dir)
        local_output_path = Path(output)
        local_artifacts_dir = Path(artifacts_dir) if artifacts_dir.strip() else None

        if norm_stage in {"cache", "all"}:
            print(
                f"[S1B cache] Caching {MODEL_ID}@{MODEL_REVISION} on CPU into "
                f"Modal Volume {HF_CACHE_VOLUME_NAME!r} (anonymous, 0 GPU seconds)..."
            )
            with cache_app.run():
                cache_summary = cache_model_weights.remote()
            print(f"[S1B cache] Done: {json.dumps(cache_summary, indent=2)}")

        if norm_stage in {"gate1", "all"}:
            engine_list = parse_engine_list(engines)
            artifacts = load_local_cellgemma_artifacts(artifacts_dir=local_artifacts_dir)
            g1_tasks = build_gate1_tasks(
                artifacts["controls_all"],
                artifacts["kg_sentences"],
                artifacts["decoders_mean_deltas"],
            )
            local_cache_dir.mkdir(parents=True, exist_ok=True)
            gate1_local_path = local_cache_dir / "gate1_results.json"

            # Merge with prior engine results when resume=True so engines can be
            # tested incrementally without overwriting prior runs.
            existing_engines: dict[str, Any] = {}
            if resume:
                if not gate1_local_path.exists():
                    download_staging_artifacts(local_cache_dir, (GATE1_STAGING_RELPATH,))
                if gate1_local_path.exists():
                    prior = json.loads(gate1_local_path.read_text(encoding="utf-8"))
                    existing_engines = dict(prior.get("engines", {}))

            for eng_name in engine_list:
                print(
                    f"[S1B gate1] Running isolated engine={eng_name!r} on gpu={gpu!r} "
                    f"({len(g1_tasks)} prompts)..."
                )
                try:
                    eng_res = _invoke_isolated_engine(
                        eng_name,
                        tasks=g1_tasks,
                        gpu=gpu,
                        batch_size=batch_size,
                        stage_mode="gate1",
                        resume=False,
                    )
                    existing_engines[eng_name] = eng_res
                    print(
                        f"[S1B gate1] {eng_name}: status={eng_res['status']}, "
                        f"load={eng_res['model_load_time_s']:.2f}s, "
                        f"gen={eng_res['generation_wall_time_s']:.2f}s, "
                        f"tok/s={eng_res['tokens_per_s']:.1f}, "
                        f"perts/min={eng_res['perturbations_per_min']:.2f}"
                    )
                except Exception as exc:
                    err_msg = f"{type(exc).__name__}: {exc}"
                    print(
                        f"[S1B gate1] Engine {eng_name!r} failed cleanly (isolated): {err_msg}",
                        file=sys.stderr,
                    )
                    existing_engines[eng_name] = {
                        "engine": eng_name,
                        "status": "failed",
                        "error": err_msg,
                        "gpu_name": gpu,
                        "model_load_time_s": 0.0,
                        "generation_wall_time_s": 0.0,
                        "wall_time_sec": 0.0,
                        "total_generated_tokens": 0,
                        "tokens_per_s": 0.0,
                        "perturbations_per_min": 0.0,
                        "records": [],
                    }

            gate1_payload = {
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "gpu_requested": gpu,
                "engines": existing_engines,
            }
            gate1_local_path.write_text(
                json.dumps(gate1_payload, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
            _upload_staging_file(gate1_local_path, GATE1_STAGING_RELPATH)
            print(f"[S1B gate1] Saved {gate1_local_path}")

        if norm_stage in {"gate2_3", "all"}:
            selected_engine = engine.strip().lower()
            if selected_engine not in SUPPORTED_ENGINES:
                raise ValueError(
                    f"Unsupported --engine {engine!r}; expected one of {SUPPORTED_ENGINES}"
                )
            artifacts = load_local_cellgemma_artifacts(artifacts_dir=local_artifacts_dir)
            g23_tasks = build_gate2_3_tasks(
                artifacts["controls_all"],
                artifacts["kg_sentences"],
                artifacts["decoders_mean_deltas"],
            )
            print(
                f"[S1B gate2_3] Running {len(g23_tasks)} tasks on engine={selected_engine!r}, "
                f"gpu={gpu!r}, batch_size={batch_size}, resume={resume}..."
            )
            run_summary = _invoke_isolated_engine(
                selected_engine,
                tasks=g23_tasks,
                gpu=gpu,
                batch_size=batch_size,
                stage_mode="gate2_3",
                resume=resume,
            )
            print(
                f"[S1B gate2_3] Done: completed={run_summary['completed_this_run']}, "
                f"resumed_skipped={run_summary['skipped_resumed']}, "
                f"errors={run_summary['errors_this_run']}, "
                f"load={run_summary['model_load_time_s']:.2f}s, "
                f"gen={run_summary['generation_wall_time_s']:.2f}s, "
                f"tok/s={run_summary['tokens_per_s']:.1f}, "
                f"perts/min={run_summary['perturbations_per_min']:.2f}"
            )
            download_staging_artifacts(local_cache_dir, (GATE2_3_STAGING_RELPATH,))

        if norm_stage in {"analyze", "all"}:
            download_staging_artifacts(local_cache_dir)
            report = run_cpu_analysis(
                input_dir=local_cache_dir,
                output_path=local_output_path,
                artifacts_dir=local_artifacts_dir,
            )
            print(f"[S1B analyze] Wrote Gate 1/2/3 CPU analysis report to {local_output_path}")
            if report.get("gate1") and report["gate1"].get("decision"):
                print("Gate 1:", report["gate1"]["decision"]["rationale"])
            if report.get("gate2") and report["gate2"].get("decision"):
                print("Gate 2:", report["gate2"]["decision"]["rationale"])
            if report.get("gate3") and report["gate3"].get("n_repeats_decision"):
                print("Gate 3:", report["gate3"]["n_repeats_decision"]["rationale"])


if __name__ == "__main__":
    cli_args = parse_cli_args()
    if cli_args.stage != "analyze":
        print(
            f"Stage {cli_args.stage!r} requires Modal GPU execution. "
            "Run via `modal run scripts/smoke_test_modal.py --stage ...` or use "
            "`--stage analyze --input-dir .cache/s1b` for offline CPU analysis.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    summary = run_cpu_analysis(
        input_dir=cli_args.input_dir,
        output_path=cli_args.output,
        artifacts_dir=cli_args.artifacts_dir,
    )
    print(f"Wrote Gate 1/2/3 CPU analysis report to {cli_args.output}")
    if summary.get("gate2") and summary["gate2"].get("decision"):
        print("Gate 2:", summary["gate2"]["decision"]["rationale"])
    if summary.get("gate3") and summary["gate3"].get("n_repeats_decision"):
        print("Gate 3:", summary["gate3"]["n_repeats_decision"]["rationale"])
