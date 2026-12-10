"""Unit tests for ``scripts/run_v2_gates_cpu.py`` (100% offline, Zero-GPU, Zero-Network)."""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import scipy.sparse as sparse
from scipy import stats

UNIT_DIR = Path(__file__).resolve().parent
REPO_ROOT = UNIT_DIR.parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(UNIT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_null_distributions as bnd  # noqa: E402
import run_benchmarks as rb  # noqa: E402
import run_s3c_external_benchmarks as s3c  # noqa: E402
import run_v2_gates_cpu as v2g  # noqa: E402

HAS_RDKIT: bool = importlib.util.find_spec("rdkit") is not None
HAS_H5PY: bool = importlib.util.find_spec("h5py") is not None

FORBIDDEN_ANYWHERE: frozenset[str] = frozenset(
    {
        "torch",
        "transformers",
        "modal",
        "pandas",
        "sklearn",
        "scikit_learn",
        "datasets",
        "bitsandbytes",
        "vllm",
        "sglang",
    }
)
LAZY_ONLY_DEPS: frozenset[str] = frozenset({"rdkit", "h5py"})


# ---------------------------------------------------------------------------
# 1. AST Zero-Heavy-Dep Top-Level Contract, LF Hygiene, & Strict --offline
# ---------------------------------------------------------------------------


def test_run_v2_gates_ast_zero_heavy_top_level_imports_and_lf_only() -> None:
    """Verify zero forbidden imports anywhere, strictly lazy rdkit/h5py, and pure LF."""
    script_path = SCRIPTS_DIR / "run_v2_gates_cpu.py"
    raw_bytes = script_path.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF bytes found in scripts/run_v2_gates_cpu.py"

    tree = ast.parse(raw_bytes.decode("utf-8"), filename=str(script_path))

    # Top-level statements must NOT import forbidden or lazy-only packages.
    top_level_found: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_ANYWHERE or root in LAZY_ONLY_DEPS:
                    top_level_found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in FORBIDDEN_ANYWHERE or root in LAZY_ONLY_DEPS:
                top_level_found.append(node.module)
    assert not top_level_found, f"Forbidden top-level imports: {top_level_found}"

    # Nowhere in the entire AST may GPU/pandas/sklearn packages be imported.
    anywhere_found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_ANYWHERE:
                    anywhere_found.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] in FORBIDDEN_ANYWHERE
        ):
            anywhere_found.append(node.module)
    assert not anywhere_found, f"Forbidden imports found anywhere: {anywhere_found}"


def test_strict_offline_forbids_http_and_raises_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--offline`` must NEVER touch HTTP and must raise ``FileNotFoundError`` on cache miss."""

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("httpx.Client MUST NOT be constructed in offline mode")

    monkeypatch.setattr(httpx, "Client", _boom)

    missing = tmp_path / "missing_artifact.parquet"
    with pytest.raises(FileNotFoundError, match="Offline mode active"):
        v2g.download_or_require_file(
            "https://example.invalid/data.parquet",
            missing,
            offline=True,
            label="synthetic_test",
        )

    # Cached file with matching MD5 passes offline cleanly without touching HTTP.
    cached = tmp_path / "cached.bin"
    payload = b"phenocel-v2-offline-check"
    cached.write_bytes(payload)
    good_md5 = v2g.compute_file_md5(cached)
    assert (
        v2g.download_or_require_file(
            "https://example.invalid/data.bin",
            cached,
            offline=True,
            expected_md5=good_md5,
            label="synthetic_cached",
        )
        == cached
    )

    # Cached file with mismatched MD5 raises ValueError offline.
    with pytest.raises(ValueError, match="Offline MD5 mismatch"):
        v2g.download_or_require_file(
            "https://example.invalid/data.bin",
            cached,
            offline=True,
            expected_md5="0" * 32,
            label="synthetic_corrupt",
        )

    # WARN-4 regression: load_or_fetch_hf_repo_audit raises FileNotFoundError offline when missing.
    with pytest.raises(FileNotFoundError, match="Offline mode active"):
        v2g.load_or_fetch_hf_repo_audit(tmp_path / "empty_hf_cache", offline=True)


def test_canonical_egfr_word_boundary_rejects_vegfr_contaminants() -> None:
    """BLOCK-1 regression: ``VEGFR inhibitor`` MUST NOT match canonical EGFR inhibitors."""
    # Pure VEGFR/PDGFR/KIT TKIs (e.g. motesanib, axitinib, sunitinib) -> MUST be False!
    assert v2g.is_canonical_egfr_inhibitor(
        "KIT inhibitor|PDGFR tyrosine kinase receptor inhibitor|VEGFR inhibitor",
        ("KIT inhibitor", "PDGFR tyrosine kinase receptor inhibitor", "VEGFR inhibitor"),
        ("KIT", "PDGFRA", "KDR", "FLT1"),
    ) == (False, False, False)
    assert v2g.is_canonical_egfr_inhibitor("VEGFR2 inhibitor", ("VEGFR2 inhibitor",), ("KDR",)) == (
        False,
        False,
        False,
    )
    assert v2g.is_canonical_egfr_inhibitor(None, (), ("FGFR1", "KDR")) == (False, False, False)

    # True EGFR inhibitors (exact MOA, slash-delimited, ERBB1, or known_targets=='EGFR') -> True!
    assert v2g.is_canonical_egfr_inhibitor("EGFR inhibitor", ("EGFR inhibitor",), ("EGFR",)) == (
        True,
        True,
        True,
    )
    assert v2g.is_canonical_egfr_inhibitor(
        "EGFR/HER2 inhibitor", ("EGFR/HER2 inhibitor",), ("ERBB2",)
    ) == (True, True, False)
    assert v2g.is_canonical_egfr_inhibitor("ERBB1 inhibitor", ("ERBB1 inhibitor",), ()) == (
        True,
        True,
        False,
    )
    assert v2g.is_canonical_egfr_inhibitor(
        "multi-targeted tyrosine kinase inhibitor", (), ("EGFR", "KDR")
    ) == (True, False, True)


def test_tahoe_bijection_tier1_salt_stripped_stereoisomer_tie_break() -> None:
    """WARN-2 regression: salt-suffixed Tahoe stereoisomers tie-break by parent drug name."""
    # Deliberately place epirubicin at row 0 BEFORE doxorubicin at row 1 so alphabetical/row
    # order would assign 'Doxorubicin (hydrochloride)' to epirubicin without salt stripping!
    shared_ik14 = "AOJJSUZBOXZQNB"
    v01_rows = [
        {"pid": f"drug_{shared_ik14}-VTZDEGQISA-N", "name": "epirubicin", "phase": "Launched"},
        {"pid": f"drug_{shared_ik14}-TZSSGZADIY-N", "name": "doxorubicin", "phase": "Launched"},
    ]
    fake_idx = _FakeIndex(v01_rows)
    ext_meta = s3c.ExtendedMetadata(
        stage1_nnz=np.zeros(2, dtype=np.int64),
        stage1_mean_directional_stability=np.zeros(2, dtype=np.float64),
        inchikey=(f"{shared_ik14}-VTZDEGQISA-N", f"{shared_ik14}-TZSSGZADIY-N"),
        smiles_canonical=("CCC", "CCC"),
    )
    # Different stereochemistry IK27s on Tahoe side so matching happens at Tier 1 (IK14)!
    tahoe_chem = [
        v2g.TahoeDrugChem(
            drug_name="Doxorubicin (hydrochloride)",
            targets=None,
            moa_broad=None,
            moa_fine=None,
            human_approved="yes",
            clinical_trials="yes",
            canonical_smiles=None,
            ik27_desalted=f"{shared_ik14}-UHFFFAOYSA-N",
            ik14_desalted=shared_ik14,
            ik27_uncharged=f"{shared_ik14}-UHFFFAOYSA-N",
            ik14_uncharged=shared_ik14,
            ik27_raw=f"{shared_ik14}-UHFFFAOYSA-N",
            ik14_raw=shared_ik14,
        ),
        v2g.TahoeDrugChem(
            drug_name="Epirubicin (hydrochloride)",
            targets=None,
            moa_broad=None,
            moa_fine=None,
            human_approved="yes",
            clinical_trials="yes",
            canonical_smiles=None,
            ik27_desalted=f"{shared_ik14}-UHFFFAOYSA-M",
            ik14_desalted=shared_ik14,
            ik27_uncharged=f"{shared_ik14}-UHFFFAOYSA-M",
            ik14_uncharged=shared_ik14,
            ik27_raw=f"{shared_ik14}-UHFFFAOYSA-M",
            ik14_raw=shared_ik14,
        ),
    ]
    bij = v2g.build_v01_to_tahoe_bijection(fake_idx, ext_meta, {}, tahoe_chem)
    assert bij.pid_to_tahoe[f"drug_{shared_ik14}-TZSSGZADIY-N"] == "Doxorubicin (hydrochloride)"
    assert bij.pid_to_tahoe[f"drug_{shared_ik14}-VTZDEGQISA-N"] == "Epirubicin (hydrochloride)"


def test_json_hygiene_and_portable_paths(tmp_path: Path) -> None:
    """Verify strict finite JSON rejection of NaN/Inf and portable path stripping."""
    with pytest.raises(ValueError, match="Non-finite float"):
        rb.assert_all_finite_json({"ok": 1.0, "bad": float("nan")})
    with pytest.raises(ValueError, match="Non-finite float"):
        rb.assert_all_finite_json({"ok": [float("inf")]})

    out_json = tmp_path / "clean.json"
    rb.write_json_strict(out_json, {"b": 1, "a": 2.5})
    raw = out_json.read_bytes()
    assert b"\r\n" not in raw
    assert raw.decode("utf-8").startswith('{\n  "a": 2.5,\n  "b": 1\n}')

    rel_str = rb._portable_path_str(Path.cwd() / "benchmarks" / "v2_gates_a_d_e.json")
    assert rel_str == "benchmarks/v2_gates_a_d_e.json"


# ---------------------------------------------------------------------------
# 2. Gate A: ECFP4 Tanimoto, Bemis-Murcko Scaffold-Hopping, & Brute-Force Parity
# ---------------------------------------------------------------------------


def test_scaffold_hopping_mask_and_exact_brute_force_parity() -> None:
    """Verify acyclic '' never collide, and vectorized masked ranking == brute-force parity."""
    # 6 synthetic drugs:
    # 0, 1: acyclic (murcko == ""), low Tanimoto (0.10) -> MUST NOT exclude each other!
    # 2, 3: same cyclic scaffold "c1ccccc1", low Tanimoto (0.25) -> MUST exclude each other!
    # 4, 5: distinct scaffolds, high Tanimoto (0.45 >= 0.40) -> MUST exclude each other!
    tan = np.array(
        [
            [1.00, 0.10, 0.05, 0.05, 0.05, 0.05],
            [0.10, 1.00, 0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 1.00, 0.25, 0.10, 0.10],
            [0.05, 0.05, 0.25, 1.00, 0.10, 0.10],
            [0.05, 0.05, 0.10, 0.10, 1.00, 0.45],
            [0.05, 0.05, 0.10, 0.10, 0.45, 1.00],
        ],
        dtype=np.float64,
    )
    scaffolds = ["", "", "c1ccccc1", "c1ccccc1", "C1CCCCC1", "c1ccncc1"]
    valid = v2g.build_scaffold_hopping_valid_mask(tan, scaffolds, tanimoto_threshold=0.40)

    # Diagonal always excluded
    assert not bool(np.any(np.diag(valid)))
    # Acyclic "" molecules MUST remain valid candidates for each other!
    assert bool(valid[0, 1]) and bool(valid[1, 0])
    # Same cyclic Murcko scaffold excluded despite Tanimoto < 0.40
    assert not bool(valid[2, 3]) and not bool(valid[3, 2])
    # High Tanimoto >= 0.40 excluded despite distinct scaffolds
    assert not bool(valid[4, 5]) and not bool(valid[5, 4])

    # Score matrix with deliberate ties to verify exact Mann-Whitney & tie-break parity!
    scores = np.array(
        [
            [9.0, 0.8, 0.5, 0.5, 0.2, 0.1],
            [0.7, 9.0, 0.7, 0.1, 0.3, 0.2],
            [0.9, 0.4, 9.0, 0.99, 0.6, 0.6],
            [0.1, 0.2, 0.99, 9.0, 0.8, 0.3],
            [0.5, 0.4, 0.3, 0.2, 9.0, 0.95],
            [0.2, 0.9, 0.4, 0.5, 0.95, 9.0],
        ],
        dtype=np.float64,
    )
    global_rows = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    # Class A: [0, 1, 2] (0 and 1 survive masking; 2 has valid positives 0, 1)
    # Class B: [2, 3] (all positives masked out -> MUST drop cleanly!)
    # Class C: [4, 5, 0] (4 loses 5 by Tanimoto>=0.40, retains 0!)
    moa_cfgs = {"exact_moa_ge2": {"cls_a": [0, 1, 2], "cls_b": [2, 3], "cls_c": [4, 5, 0]}}

    got = v2g.evaluate_scaffold_hopping_on_pool(scores, global_rows, moa_cfgs, valid)[
        "exact_moa_ge2"
    ]

    # Brute-force reference calculation for exact parity check
    expected_cls_aucs: list[float] = []
    expected_cls_mrrs: list[float] = []
    q_union_pos: dict[int, set[int]] = {}
    for members in moa_cfgs["exact_moa_ge2"].values():
        q_aucs: list[float] = []
        q_mrrs: list[float] = []
        for q in members:
            cands = np.flatnonzero(valid[q])
            pos_local = [m for m in members if m != q and bool(valid[q, m])]
            if not pos_local or len(pos_local) == int(cands.size):
                continue
            q_union_pos.setdefault(q, set()).update(pos_local)
            cand_map = {int(c): idx for idx, c in enumerate(cands.tolist())}
            pos_in_cands = np.asarray([cand_map[m] for m in pos_local], dtype=np.int64)
            s_q = scores[q, cands]
            r_avg = stats.rankdata(s_q, method="average")
            n_p = pos_in_cands.size
            n_n = cands.size - n_p
            u = float(np.sum(r_avg[pos_in_cands])) - n_p * (n_p + 1) / 2.0
            q_aucs.append(u / (n_p * n_n))

            order = np.lexsort((global_rows[cands], -s_q))
            inv_r = np.empty(cands.size, dtype=np.int64)
            inv_r[order] = np.arange(1, cands.size + 1)
            q_mrrs.append(1.0 / float(np.min(inv_r[pos_in_cands])))
        if q_aucs:
            expected_cls_aucs.append(float(np.mean(q_aucs)))
            expected_cls_mrrs.append(float(np.mean(q_mrrs)))

    assert got["n_classes"] == 2  # cls_b dropped completely!
    assert got["n_pos_pairs_dropped"] == 4  # (2,3), (3,2), (4,5), (5,4)
    assert math.isclose(got["macro_auroc"], float(np.mean(expected_cls_aucs)), abs_tol=1e-12)
    assert math.isclose(got["macro_mrr"], float(np.mean(expected_cls_mrrs)), abs_tol=1e-12)


@pytest.mark.skipif(not HAS_RDKIT, reason="RDKit optional extra not installed in base [dev]")
def test_rdkit_ecfp4_and_murcko_acyclic_and_stereoisomers() -> None:
    """Verify RDKit ECFP4 Tanimoto + Bemis-Murcko stereoisomer equality & acyclic safety."""
    smiles = [
        "CCCCCCC",  # acyclic heptane -> murcko ""
        "CC(=O)O",  # acyclic acetic acid -> murcko ""
        "C[C@@H](N)c1ccccc1",  # (R)-1-phenylethylamine -> murcko c1ccccc1
        "C[C@H](N)c1ccccc1",  # (S)-1-phenylethylamine -> same murcko c1ccccc1 (achiral)
        "c1ccc2ccccc2c1",  # naphthalene -> distinct murcko
    ]
    tan, scafs, n_failed, n_acyclic = v2g.compute_ecfp4_tanimoto_and_scaffolds(smiles)
    assert n_failed == 0
    assert n_acyclic == 2
    assert scafs[0] == "" and scafs[1] == ""
    assert scafs[2] == scafs[3] == "c1ccccc1"
    assert scafs[4] != scafs[2] and scafs[4] != ""
    assert np.allclose(tan, tan.T, atol=1e-12)
    assert np.allclose(np.diag(tan), 1.0, atol=1e-12)

    valid = v2g.build_scaffold_hopping_valid_mask(tan, scafs, tanimoto_threshold=0.40)
    assert bool(valid[0, 1]) and bool(valid[1, 0])  # acyclic molecules do NOT collide!
    assert not bool(valid[2, 3]) and not bool(valid[3, 2])  # stereoisomers excluded!


# ---------------------------------------------------------------------------
# 3. Gate A: Strict 1:1 Priority Bijection (Desalting + Salt Blocklist + Spaces)
# ---------------------------------------------------------------------------


class _FakeMeta:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.perturbation_id = tuple(r["pid"] for r in rows)
        self.name = tuple(r["name"] for r in rows)
        self.modality = tuple("small_molecule" for _ in rows)
        self.clinical_phase = tuple(r.get("phase", "Launched") for r in rows)
        self.benchmark_alias = tuple(r.get("alias") for r in rows)
        self.merged_synonyms = tuple(tuple(r.get("syns", ())) for r in rows)


class _FakeIndex:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.metadata = _FakeMeta(rows)
        self.n_perturbations = len(rows)


@pytest.mark.skipif(not HAS_RDKIT, reason="RDKit optional extra not installed in base [dev]")
def test_v01_to_tahoe_bijection_desalting_priority_and_salt_blocklist() -> None:
    """Test Tier 0 desalted InChIKey-27 > Tier 1 IK-14 > Tier 2 norm_name + salt blocklist."""
    # Aspirin, L-alanine, (S)-ibuprofen, and a name-only drug
    Chem, _DS, inchi, _rfg, _M, _std = v2g._import_rdkit_v2()
    ik_aspirin = str(inchi.MolToInchiKey(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))).upper()
    ik_l_ala = str(inchi.MolToInchiKey(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))).upper()

    v01_rows = [
        {"pid": f"drug_{ik_aspirin}", "name": "aspirin", "phase": "Launched"},
        {"pid": f"drug_{ik_l_ala}", "name": "l-alanine", "phase": "Launched"},
        {"pid": "drug_ZZZZZZZZZZZZZZ-YYYYYYYYYY-N", "name": "verteporfin", "phase": "Launched"},
        {"pid": "drug_AAAAAAAAAAAAAA-BBBBBBBBBB-N", "name": "sodium", "phase": "Launched"},
    ]
    fake_idx = _FakeIndex(v01_rows)
    ext_meta = s3c.ExtendedMetadata(
        stage1_nnz=np.zeros(4, dtype=np.int64),
        stage1_mean_directional_stability=np.zeros(4, dtype=np.float64),
        inchikey=(
            ik_aspirin,
            ik_l_ala,
            "ZZZZZZZZZZZZZZ-YYYYYYYYYY-N",
            "AAAAAAAAAAAAAA-BBBBBBBBBB-N",
        ),
        smiles_canonical=("CC(=O)Oc1ccccc1C(=O)O", "C[C@H](N)C(=O)O", "CCC", "CCC"),
    )

    tahoe_rows = [
        # Sodium salt of aspirin -> MUST desalt to match aspirin in Tier 0!
        {"drug": "Aspirin sodium ", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"},
        # D-alanine (enantiomer of L-alanine) -> same IK14, different IK27 -> Tier 1!
        {"drug": "D-Alanine", "canonical_smiles": "C[C@@H](N)C(=O)O"},
        # Null SMILES + trailing space + salt word -> Tier 2 norm_name!
        {"drug": "Verteporfin hydrochloride ", "canonical_smiles": None},
        # Bare salt name -> MUST NOT match via BARE_SALT_BLOCKLIST!
        {"drug": "sodium", "canonical_smiles": None},
    ]
    chem_rows, n_smi, n_prs = v2g.extract_tahoe_drug_chemistry(tahoe_rows)
    assert n_smi == 2 and n_prs == 2

    bij = v2g.build_v01_to_tahoe_bijection(fake_idx, ext_meta, {}, chem_rows)
    assert bij.pid_to_tahoe[f"drug_{ik_aspirin}"] == "Aspirin sodium"
    assert bij.pid_to_tier[f"drug_{ik_aspirin}"] == 0
    assert bij.pid_to_tahoe[f"drug_{ik_l_ala}"] == "D-Alanine"
    assert bij.pid_to_tier[f"drug_{ik_l_ala}"] == 1
    assert bij.pid_to_tahoe["drug_ZZZZZZZZZZZZZZ-YYYYYYYYYY-N"] == "Verteporfin hydrochloride"
    assert bij.pid_to_tier["drug_ZZZZZZZZZZZZZZ-YYYYYYYYYY-N"] == 2
    assert "drug_AAAAAAAAAAAAAA-BBBBBBBBBB-N" not in bij.pid_to_tahoe
    assert "sodium" in bij.unmatched_tahoe_drugs

    # Sensitivity compoundinfo_beta mapping (Adjustment #3)
    ci_rows = [
        {"inchi_key": ik_aspirin, "cmap_name": "aspirin", "compound_aliases": ""},
        {
            "inchi_key": "XXXXXXXXXXXXXX-YYYYYYYYYY-N",
            "cmap_name": "verteporfin",
            "compound_aliases": "",
        },
        {"inchi_key": "", "cmap_name": "sodium", "compound_aliases": ""},
    ]
    ci_map = v2g.map_v01_to_compoundinfo_beta(fake_idx, ext_meta, {}, ci_rows)
    assert f"drug_{ik_aspirin}" in ci_map["matched_pids"]
    assert "drug_ZZZZZZZZZZZZZZ-YYYYYYYYYY-N" in ci_map["matched_pids"]
    assert "drug_AAAAAAAAAAAAAA-BBBBBBBBBB-N" not in ci_map["matched_pids"]


# ---------------------------------------------------------------------------
# 4. Gate D1: Moderated Mode C Shrinkage, Effect Floor, & Stage 1<->2 Guard
# ---------------------------------------------------------------------------


def test_moderated_mode_c_eliminates_inert_false_positive_and_alerts() -> None:
    """Verify s0 shrinkage demotes inert low-RMS hit, delta_min fires alert, & S1 guard works."""
    n_genes = 1001
    # 5 synthetic drugs (query: direction='down', so negative LFC is desired):
    # 0: inert false positive (tiny LFC=-0.01, tiny off-target RMS=0.0005 -> wins unmoderated!)
    # 1: true potent modulator (strong LFC=-0.60, moderate RMS=0.10, strong supporting S1=-0.8)
    # 2: contradictory Stage 1 drug (strong LFC=-0.70, moderate RMS=0.10, OPPOSITE S1=+0.5)
    # 3: Stage 1 zero drug (LFC=-0.30, RMS=0.10, S1=0.0 -> passes no_contra, fails require_s1)
    # 4: background distractor (LFC=+0.20, RMS=0.10, S1=+0.2)
    lfc = np.array([-0.01, -0.60, -0.70, -0.30, 0.20], dtype=np.float64)
    s1 = np.array([0.0, -0.8, 0.5, 0.0, 0.2], dtype=np.float64)
    rms_off = np.array([0.0005, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    l2_norm = np.sqrt(rms_off**2 * (n_genes - 1) + lfc**2)

    res = v2g.evaluate_moderated_mode_c_query(
        lfc_target=lfc,
        stage1_target=s1,
        stage2_l2_norm=l2_norm,
        n_genes=n_genes,
        direction="down",
        drug_names=["inert_fp", "true_inhib", "contra_s1", "zero_s1", "wrong_sign"],
        drug_pids=[f"drug_{i}" for i in range(5)],
        drug_moas=[None, "EGFR inhibitor", None, None, None],
        drug_phases=["Launched"] * 5,
        drug_global_rows=np.arange(5, dtype=np.int64),
        viability_z=np.zeros(5, dtype=np.float64),
        promiscuity=np.zeros(5, dtype=np.float64),
        positive_local_indices=[1],
        tracked_drug_names_lower=["inert_fp", "true_inhib", "contra_s1", "zero_s1"],
    )

    grid = res["grid_results"]
    # Unmoderated v0.1 baseline: inert_fp ranks #1 (0.01/0.0005=20 > 0.70/0.10=7)!
    base_cfg = grid["v01_1e-8__delta_0.00__s1_none"]
    assert base_cfg["top5_eligible"][0]["name"] == "inert_fp"
    assert not base_cfg["low_dynamic_range_alert"]

    # Moderated (median s0=0.10) + floor 0.05 + no_contradiction:
    # inert_fp eliminated by floor, contra_s1 eliminated by Stage 1 guard -> true_inhib is #1!
    mod_nc = grid["median_rms_off__delta_0.05__s1_no_contradiction"]
    assert mod_nc["top5_eligible"][0]["name"] == "true_inhib"
    assert not mod_nc["tracked_drugs"]["inert_fp"]["eligible"]
    assert not mod_nc["tracked_drugs"]["contra_s1"]["eligible"]
    assert mod_nc["tracked_drugs"]["zero_s1"]["eligible"]
    assert mod_nc["canonical_positives_eval"]["auroc_two_tier"] == 1.0

    # require_stage1_support also excludes zero_s1 (keeps only true_inhib!)
    mod_req = grid["median_rms_off__delta_0.05__s1_require_stage1_support"]
    assert mod_req["n_eligible"] == 1
    assert not mod_req["tracked_drugs"]["zero_s1"]["eligible"]
    assert mod_req["top5_eligible"][0]["name"] == "true_inhib"

    # Low dynamic range alert fires when max_signed_lfc < delta_min
    low_res = v2g.evaluate_moderated_mode_c_query(
        lfc_target=np.array([0.005, 0.01, -0.02], dtype=np.float64),
        stage1_target=np.zeros(3, dtype=np.float64),
        stage2_l2_norm=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        n_genes=n_genes,
        direction="up",
        drug_names=["a", "b", "c"],
        drug_pids=["p0", "p1", "p2"],
        drug_moas=[None, None, None],
        drug_phases=["Launched"] * 3,
        drug_global_rows=np.arange(3, dtype=np.int64),
        viability_z=np.zeros(3, dtype=np.float64),
        promiscuity=np.zeros(3, dtype=np.float64),
    )
    assert low_res["grid_results"]["median_rms_off__delta_0.05__s1_none"]["low_dynamic_range_alert"]
    assert not low_res["grid_results"]["median_rms_off__delta_0.00__s1_none"][
        "low_dynamic_range_alert"
    ]


# ---------------------------------------------------------------------------
# 5. Gate D2: Decoupled Szalai Axes & Strict Two-Tier Mode B Fairness
# ---------------------------------------------------------------------------


def test_decoupled_szalai_axes_and_two_tier_mode_b_fairness() -> None:
    """Verify exact parity of combined Szalai, orthogonality of axes, and two-tier relegation."""
    vocab = list(bnd.SZALAI_STRESS_UP) + list(bnd.SZALAI_PROLIF_DOWN) + [f"G{i}" for i in range(20)]
    g = len(vocab)
    # 6 small_molecule rows + 2 crispr rows (CRISPR rows must NOT shift drug-anchored median/MAD!)
    rng = np.random.default_rng(42)
    mat = rng.normal(0.0, 0.05, size=(8, g))
    # Row 0: pure acute stress (high DDIT3..HSPA1A, zero proliferation genes)
    mat[0, :6] = 2.0
    mat[0, 6:10] = 0.0
    # Row 1: pure proliferation arrest (zero stress genes, strongly negative MKI67..BIRC5)
    mat[1, :6] = 0.0
    mat[1, 6:10] = -2.0
    # Rows 6, 7: extreme CRISPR perturbations
    mat[6, :6] = 50.0
    mat[7, 6:10] = -50.0

    csr = sparse.csr_matrix(mat.astype(np.float32))
    modalities = ["small_molecule"] * 6 + ["crispr_knockdown"] * 2

    ref_comb = bnd.compute_szalai_guardrail(csr, vocab, modalities)
    dec = v2g.compute_decoupled_szalai_axes(csr, vocab, modalities)

    assert np.allclose(dec["szalai_combined"]["z"], ref_comb["viability_stress_score"], atol=1e-5)
    # Pure stress row scores strongly on acute_stress_z, near baseline on prolif_arrest_z
    assert dec["acute_stress_z"]["z"][0] > 3.0
    assert dec["prolif_arrest_z"]["z"][1] > 3.0
    assert dec["acute_stress_z"]["z"][0] > dec["acute_stress_z"]["z"][1] + 2.0
    assert dec["prolif_arrest_z"]["z"][1] > dec["prolif_arrest_z"]["z"][0] + 2.0

    # Changing CRISPR rows must leave drug-anchored median/scale IDENTICAL
    mat2 = mat.copy()
    mat2[6, :6] = -100.0
    dec2 = v2g.compute_decoupled_szalai_axes(
        sparse.csr_matrix(mat2.astype(np.float32)), vocab, modalities
    )
    assert dec["acute_stress_z"]["ref_median"] == dec2["acute_stress_z"]["ref_median"]
    assert dec["acute_stress_z"]["ref_scale"] == dec2["acute_stress_z"]["ref_scale"]

    # Strict two-tier full-permutation fairness in Mode B:
    # Relegating a top positive keeps U=6 and |P|=2 constant, ranking it strictly below unflagged.
    u_ids = [f"d{i}" for i in range(6)]
    pos_ids = {"d0", "d2"}
    taus = np.array([-95.0, -90.0, -80.0, -50.0, -20.0, 10.0], dtype=np.float64)
    zeros = np.zeros(6, dtype=np.float64)
    relegate = np.array([True, False, False, False, False, False], dtype=np.bool_)

    m_unfilt, top_u = s3c.evaluate_mode_b_method_on_universe(
        universe_ids=u_ids,
        positive_ids=pos_ids,
        auroc_scores=-taus,
        sort_primary=taus,
        sort_secondary=zeros,
        relegate_mask=None,
        strict_sign_eligible_mask=taus < 0.0,
    )
    m_releg, top_r = s3c.evaluate_mode_b_method_on_universe(
        universe_ids=u_ids,
        positive_ids=pos_ids,
        auroc_scores=np.where(relegate, -1000.0 - taus, 1000.0 - taus),
        sort_primary=taus,
        sort_secondary=zeros,
        relegate_mask=relegate,
        strict_sign_eligible_mask=taus < 0.0,
    )
    assert m_unfilt["n_universe"] == m_releg["n_universe"] == 6
    assert m_unfilt["n_positives"] == m_releg["n_positives"] == 2
    assert m_unfilt["best_rank"] == 1
    assert m_releg["best_rank"] == 2  # d0 relegated to rank 6, d2 now rank 2
    assert 0 in top_u and 0 not in top_r


# ---------------------------------------------------------------------------
# 6. Gate E: Continuous Stage 2 Nulls, Col-Then-Row Z-Score, & 0-Line Organ None
# ---------------------------------------------------------------------------


def test_continuous_stage2_nulls_and_col_then_row_scale_invariance() -> None:
    """Verify continuous-only Q=301 tau bounds and col_then_row gene-scale removal."""
    rng = np.random.default_rng(7)
    m, g = 24, 80
    raw = rng.normal(0.0, 0.2, size=(m, g)).astype(np.float64)
    # Inject 100x scale inflation into gene 0 to simulate high-basal housekeeping dominance.
    raw[:, 0] *= 100.0
    lfc_f16 = raw.astype(np.float16)

    z_row = v2g.standardize_stage2_matrix(lfc_f16, mode="row_robust_zscore")
    z_col_row = v2g.standardize_stage2_matrix(lfc_f16, mode="col_then_row_zscore")

    # Under row_robust_zscore, gene 0 completely dominates variance across drugs;
    # under col_then_row_zscore, gene 0 is normalized to O(1) dispersion like all other genes.
    assert float(np.std(z_row[:, 0])) > 20.0 * float(np.median(np.std(z_row[:, 1:], axis=0)))
    assert float(np.std(z_col_row[:, 0])) < 3.0 * float(np.median(np.std(z_col_row[:, 1:], axis=0)))

    # WARN-4 regression: constant / zero-variance column stays strictly finite in col_then_row.
    raw_const = raw.copy()
    raw_const[:, 1] = 0.25
    raw_const[:, 2] = 0.0
    z_const = v2g.standardize_stage2_matrix(
        raw_const.astype(np.float16), mode="col_then_row_zscore"
    )
    assert np.all(np.isfinite(z_const))
    assert float(np.std(z_const[:, 1])) < 1e-6 or np.all(np.isfinite(z_const[:, 1]))

    nulls = v2g.build_continuous_stage2_nulls(
        lfc_f16, mode="row_robust_zscore", top_ns=(15, 10), sample_cols=12
    )
    tau_mat = nulls["metrics"]["stage2_xsum_n15"]["tau"]
    assert np.all(np.isfinite(tau_mat))
    assert float(np.min(tau_mat)) >= -100.0 and float(np.max(tau_mat)) <= 100.0
    assert nulls["metrics"]["stage2_xsum_n15"]["q_matrix"].shape == (m, bnd.QUANTILE_GRID_SIZE)

    # Exact sign-reversal symmetry on continuous query scoring
    q_vec = z_row[0]
    sc_pos = v2g.score_continuous_query_against_z_catalog(
        q_vec,
        nulls["z_mat"],
        top_n=15,
        q_xsum_f32=nulls["metrics"]["stage2_xsum_n15"]["q_matrix"],
        quantile_grid_f64=nulls["quantile_grid_f64"],
    )
    sc_neg = v2g.score_continuous_query_against_z_catalog(
        -q_vec,
        nulls["z_mat"],
        top_n=15,
        q_xsum_f32=nulls["metrics"]["stage2_xsum_n15"]["q_matrix"],
        quantile_grid_f64=nulls["quantile_grid_f64"],
    )
    assert np.allclose(sc_pos["xsum_raw"], -sc_neg["xsum_raw"], atol=1e-12)
    assert np.allclose(sc_pos["xsum_tau"], -sc_neg["xsum_tau"], atol=1e-12)


def test_tahoe_streaming_aggregator_zero_line_organ_returns_none_and_keeps_solvate(
    tmp_path: Path,
) -> None:
    """Verify 0-line organ -> None (Adjustment #2), trailing space strip, & DMSO solvate kept."""
    plate_path = tmp_path / "plate_plate1.parquet"
    tbl = pa.table(
        {
            "cell_line": ["CVCL_LUNG1", "CVCL_LUNG1", "CVCL_LUNG1", "CVCL_LUNG1"],
            "treatment": [
                "[('Erdafitinib ', 0.05, 'uM')]",
                "[('Trametinib (DMSO_TF solvate)', 0.5, 'uM')]",
                "[('DMSO_TF', 0.05, 'uM')]",
                "[('Erdafitinib', 5.0, 'uM')]",
            ],
            "GENE1": [1.0, -2.0, 99.0, 3.0],
            "GENE2": [0.5, 1.5, 99.0, 1.5],
        }
    )
    pq.write_table(tbl, plate_path)

    cl_map = {
        "CVCL_LUNG1": ("A549", "Lung"),
        "CVCL_BREAST_ABSENT": ("MCF7", "Breast"),
    }
    agg = v2g.aggregate_tahoe_cell_eval_plates([plate_path], cl_map)

    assert agg["ingest_summary"]["n_rows_skipped_vehicle"] == 1
    # Trailing space stripped & Trametinib DMSO_TF solvate preserved!
    assert "Erdafitinib" in agg["pan_all_doses"].drugs
    assert "Trametinib (DMSO_TF solvate)" in agg["pan_all_doses"].drugs
    assert "DMSO_TF" not in agg["pan_all_doses"].drugs

    # Lung has 1 line -> valid catalog; Breast has 0 lines in cell_eval -> strictly None!
    assert agg["organ_catalogs"]["Lung"] is not None
    assert agg["organ_catalogs"]["Breast"] is None
    assert agg["organ_coverage_audit"]["target_5_organs"]["Breast"]["n_lines_in_cell_eval"] == 0
    assert agg["organ_coverage_audit"]["target_5_organs"]["Lung"]["n_lines_in_cell_eval"] == 1


# ---------------------------------------------------------------------------
# 7. Gate E4: Replogle HDF5 Reader (Legacy __categories + Modern + Promoters)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_H5PY, reason="h5py optional extra not installed in base [dev]")
def test_read_replogle_h5ad_legacy_categories_promoters_and_controls(tmp_path: Path) -> None:
    """Test legacy AnnData 0.1.0 ``var/__categories``, obs parsing, controls, & promoter mean."""
    import h5py

    h5_path = tmp_path / "synthetic_replogle_legacy.h5ad"
    x = np.array(
        [
            [1.0, 3.0, 5.0, 7.0],  # MYC P1
            [3.0, 5.0, 7.0, 9.0],  # MYC P2 -> mean with P1 is [2, 4, 6, 8]
            [9.0, 9.0, 9.0, 9.0],  # core_control=True -> excluded
            [8.0, 8.0, 8.0, 8.0],  # core_control=False but non-targeting -> excluded
            [2.0, 4.0, 6.0, 8.0],  # HLA-A with hyphen + nan ENSG -> retained!
        ],
        dtype=np.float32,
    )
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as fh:
        fh.create_dataset("X", data=x)
        obs = fh.create_group("obs")
        obs.create_dataset(
            "gene_transcript",
            data=np.array(
                [
                    "100_MYC_P1_ENSG00000136997",
                    "101_MYC_P2_ENSG00000136997",
                    "102_ctrl_P1_ENSG00000000001",
                    "103_non-targeting_non-targeting_non-targeting",
                    "104_HLA-A_P1P2_nan",
                ],
                dtype=object,
            ),
            dtype=str_dt,
        )
        obs.create_dataset("core_control", data=np.array([False, False, True, False, False]))

        var = fh.create_group("var")
        cats = var.create_group("__categories")
        # Legacy AnnData 0.1.0 int16 codes with 1 duplicate var symbol ('DUPG')
        cats.create_dataset(
            "gene_name",
            data=np.array(["GENE_A", "DUPG", "GENE_B"], dtype=object),
            dtype=str_dt,
        )
        var.create_dataset("gene_name", data=np.array([0, 1, 1, 2], dtype=np.int16))
        var.create_dataset(
            "gene_id",
            data=np.array(["ENSG1", "ENSG2", "ENSG3", "ENSG4"], dtype=object),
            dtype=str_dt,
        )

    ds = v2g.read_replogle_h5ad(h5_path, dataset_name="synth_legacy")
    assert ds.n_obs_raw == 5
    assert ds.n_obs_core_control == 1
    assert ds.n_obs_non_targeting_excluded == 2
    assert ds.n_obs_retained == 3
    assert ds.n_obs_unique_genes == 2
    assert ds.n_obs_multi_promoter_genes == 1
    assert ds.perturbed_genes == ("HLA-A", "MYC")
    assert ds.n_var_raw == 4
    assert ds.n_var_unique_genes == 3
    assert ds.n_var_duplicate_symbols_merged == 1
    assert ds.var_genes == ("GENE_A", "DUPG", "GENE_B")

    # Verify MYC promoter mean AND DUPG column merge mean:
    # MYC raw: [1,3,5,7] & [3,5,7,9] -> var merged: [1,4,7] & [3,6,9] -> mean: [2,5,8]
    myc_i = ds.perturbed_genes.index("MYC")
    assert np.allclose(ds.matrix_f32[myc_i], np.array([2.0, 5.0, 8.0], dtype=np.float32), atol=1e-6)
    hla_i = ds.perturbed_genes.index("HLA-A")
    assert np.allclose(ds.matrix_f32[hla_i], np.array([2.0, 5.0, 8.0], dtype=np.float32), atol=1e-6)

    # Also verify modern AnnData {categories, codes} layout AND +inf sanitization works cleanly.
    h5_modern = tmp_path / "synthetic_replogle_modern.h5ad"
    x_inf = np.array([[1.0, np.inf], [2.0, -3.0]], dtype=np.float32)
    with h5py.File(h5_modern, "w") as fh:
        fh.create_dataset("X", data=x_inf)
        obs = fh.create_group("obs")
        obs.create_dataset(
            "gene_transcript",
            data=np.array(
                ["1_TP53_P1_ENSG00000141510", "2_EGFR_P1_ENSG00000146648"], dtype=object
            ),
            dtype=str_dt,
        )
        var = fh.create_group("var")
        gn_grp = var.create_group("gene_name")
        gn_grp.create_dataset("categories", data=np.array(["G1", "G2"], dtype=object), dtype=str_dt)
        gn_grp.create_dataset("codes", data=np.array([1, 0], dtype=np.int8))

    ds_mod = v2g.read_replogle_h5ad(h5_modern)
    assert ds_mod.var_genes == ("G2", "G1")
    assert ds_mod.perturbed_genes == ("EGFR", "TP53")
    assert ds_mod.n_raw_inf_entries == 1
    assert dict(ds_mod.nonfinite_gene_counts) == {"G1": 1}
    assert np.all(np.isfinite(ds_mod.matrix_f32))
    assert float(ds_mod.matrix_f32[ds_mod.perturbed_genes.index("TP53"), 1]) == 0.0
