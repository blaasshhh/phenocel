"""Unit tests for ``phenocel.io`` readers (discrete, DE tables, and lazy ``.h5ad``)."""

from __future__ import annotations

import gzip
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from phenocel.io import (
    detect_de_format,
    load_de_table,
    load_discrete_signature,
    load_h5ad,
    load_signature_from_table,
)

HAS_H5PY = importlib.util.find_spec("h5py") is not None


def test_load_discrete_signature_normalizes_aliases_and_flags_conflicts() -> None:
    sig = load_discrete_signature(
        up_genes=["PDL1", "ENSG00000146648.19", "TP53", "FAKE_GENE"],
        down_genes=["MLL", "H3F3A", "TP53", "ASP"],
    )
    assert sig.source_format == "discrete"
    assert sig.is_quantitative is False
    # TP53 appeared in both up and down -> excluded as conflict / not_measured
    assert sig.up_genes == ("CD274", "EGFR")
    assert sig.down_genes == ("KMT2A", "H3-3A")
    assert sig.not_measured_genes == ("TP53",)
    assert sig.lfc == {}
    assert sig.id_mapping_report.n_ambiguous == 1
    assert sig.id_mapping_report.n_unresolved == 1


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        (["", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"], "deseq2"),
        (["gene", "logFC", "logCPM", "LR", "PValue", "FDR"], "edger"),
        (["symbol", "logFC", "AveExpr", "t", "P.Value", "adj.P.Val", "B"], "limma"),
        (["group", "names", "scores", "logfoldchanges", "pvals", "pvals_adj"], "scanpy"),
        (["target", "feature", "fold_change", "p_value", "fdr"], "cell_eval2"),
        (["gene_symbol", "lfc"], "generic"),
    ],
)
def test_detect_de_format_auto_detection(columns: list[str], expected: str) -> None:
    assert detect_de_format(columns) == expected


def test_deseq2_csv_tara_nonfinite_and_duplicate_policies(tmp_path: Path) -> None:
    # R write.csv style unnamed first index column, aliases/Ensembl duplicates, NA/Inf values.
    csv_path = tmp_path / "deseq2_results.csv"
    csv_path.write_text(
        '"","baseMean","log2FoldChange","lfcSE","stat","pvalue","padj"\n'
        '"PDL1",120.5,2.40,0.3,8.0,1e-10,1e-8\n'
        '"CD274",90.1,1.10,0.4,2.5,1e-3,1e-2\n'
        '"ENSG00000146648.19",500.0,-1.85,0.2,-9.2,1e-12,1e-10\n'
        '"MLL",10.0,NA,0.5,NA,NA,NA\n'
        '"H3F3A",15.0,Inf,0.2,Inf,0.0,0.0\n'
        '"MTOR",200.0,-0.0,0.1,0.0,0.99,0.99\n'
        '"UNKNOWN_999",50.0,3.0,0.2,5.0,1e-5,1e-4\n',
        encoding="utf-8",
        newline="\n",
    )

    sig = load_signature_from_table(csv_path)
    assert sig.source_format == "deseq2"
    assert sig.is_quantitative is True
    # Duplicate PDL1 + CD274 -> max_abs_stat picks PDL1 (stat=8.0, lfc=2.40)
    assert sig.lfc["CD274"] == pytest.approx(2.40, abs=1e-5)
    assert sig.stat["CD274"] == pytest.approx(8.0, abs=1e-5)
    assert sig.lfc["EGFR"] == pytest.approx(-1.85, abs=1e-5)
    # Measured 0.0 (MTOR) stays measured as 0.0, distinct from NA/Inf (KMT2A, H3-3A)!
    assert "MTOR" in sig.lfc
    assert sig.lfc["MTOR"] == 0.0
    assert "KMT2A" not in sig.lfc
    assert "H3-3A" not in sig.lfc
    assert set(sig.not_measured_genes) == {"KMT2A", "H3-3A"}
    assert sig.nonfinite_audit.n_nan == 1
    assert sig.nonfinite_audit.n_pos_inf == 1
    assert sig.nonfinite_audit.n_reclassified_to_not_measured == 2
    assert sig.id_mapping_report.n_unresolved == 1

    # Mean duplicate policy averages finite measured rows only.
    tbl_mean = load_de_table(csv_path, duplicate_policy="mean")
    cd274_idx = tbl_mean.genes.index("CD274")
    kmt2a_idx = tbl_mean.genes.index("KMT2A")
    assert tbl_mean.lfc_matrix[0, cd274_idx] == pytest.approx(1.75, abs=1e-5)
    assert math.isnan(float(tbl_mean.lfc_matrix[0, kmt2a_idx]))
    assert bool(tbl_mean.measured_mask[0, kmt2a_idx]) is False

    # Error duplicate policy rejects duplicate canonical genes.
    with pytest.raises(ValueError, match="Duplicate gene"):
        load_de_table(csv_path, duplicate_policy="error")


def test_edger_limma_scanpy_and_celleval2_parquet_readers(tmp_path: Path) -> None:
    # 1. edgeR TSV.gz
    edger_path = tmp_path / "edger.tsv.gz"
    with gzip.open(edger_path, "wt", encoding="utf-8", newline="\n") as fh:
        fh.write("gene\tlogFC\tlogCPM\tLR\tPValue\tFDR\n")
        fh.write("AURKB\t-2.1\t5.2\t25.4\t1e-6\t1e-5\n")
        fh.write("PLK1\t1.9\t4.8\t21.0\t2e-6\t2e-5\n")
    sig_edger = load_signature_from_table(edger_path, padj_threshold=0.01)
    assert sig_edger.source_format == "edger"
    assert sig_edger.up_genes == ("PLK1",)
    assert sig_edger.down_genes == ("AURKB",)

    # 2. limma TSV
    limma_path = tmp_path / "limma.tsv"
    limma_path.write_text(
        "symbol\tlogFC\tAveExpr\tt\tP.Value\tadj.P.Val\tB\n"
        "CDK4\t-1.4\t6.0\t-6.2\t1e-5\t0.002\t4.1\n"
        "CDK6\t0.2\t5.0\t0.9\t0.4\t0.65\t-2.0\n",
        encoding="utf-8",
        newline="\n",
    )
    sig_limma = load_signature_from_table(limma_path, padj_threshold=0.05)
    assert sig_limma.source_format == "limma"
    assert sig_limma.down_genes == ("CDK4",)
    assert sig_limma.up_genes == ()
    assert "CDK6" in sig_limma.lfc

    # 3. scanpy rank_genes_groups multi-group CSV
    scanpy_path = tmp_path / "scanpy_rgg.csv"
    scanpy_path.write_text(
        "group,names,scores,logfoldchanges,pvals,pvals_adj\n"
        "cluster_0,EGFR,5.4,1.7,1e-7,1e-5\n"
        "cluster_0,TP53,-4.1,-1.3,1e-5,1e-3\n"
        "cluster_1,MTOR,-6.0,-2.0,1e-8,1e-6\n",
        encoding="utf-8",
        newline="\n",
    )
    tbl_sc = load_de_table(scanpy_path)
    assert tbl_sc.source_format == "scanpy"
    assert tbl_sc.perturbations == ("cluster_0", "cluster_1")
    # Unmeasured cell (cluster_1, EGFR) MUST be NaN (Tara), NEVER 0.0!
    egfr_idx = tbl_sc.genes.index("EGFR")
    assert math.isnan(float(tbl_sc.lfc_matrix[1, egfr_idx]))
    assert bool(tbl_sc.measured_mask[1, egfr_idx]) is False
    with pytest.raises(ValueError, match="specify perturbation="):
        load_signature_from_table(scanpy_path)
    sig_c1 = load_signature_from_table(scanpy_path, perturbation="cluster_1")
    assert sig_c1.down_genes == ("MTOR",)

    # 4. ArcInstitute/cell-eval2 Parquet unthresholded DE contract
    ce_path = tmp_path / "cell_eval2_de.parquet"
    ce_tbl = pa.table(
        {
            "target": ["MTOR_KD", "MTOR_KD", "ABL1_KD"],
            "feature": ["ENSG00000198793.13", "P04637", "ABL1"],
            "fold_change": [-2.3, float("-inf"), -1.5],
            "p_value": [1e-9, float("nan"), 1e-6],
            "fdr": [1e-7, float("nan"), 1e-4],
        }
    )
    pq.write_table(ce_tbl, ce_path)
    loaded_ce = load_de_table(ce_path)
    assert loaded_ce.source_format == "cell_eval2"
    assert loaded_ce.perturbations == ("MTOR_KD", "ABL1_KD")
    assert set(loaded_ce.genes) == {"MTOR", "TP53", "ABL1"}
    tp53_j = loaded_ce.genes.index("TP53")
    assert math.isnan(float(loaded_ce.lfc_matrix[0, tp53_j]))
    assert loaded_ce.nonfinite_audit.n_neg_inf == 1
    assert loaded_ce.nonfinite_audit.affected_genes == {"TP53": 1}


def test_h5ad_missing_h5py_raises_actionable_import_error(tmp_path: Path) -> None:
    """When h5py is blocked, ``phenocel.io`` still imports cleanly and load_h5ad gives guidance."""
    dummy = tmp_path / "missing.h5ad"
    script = (
        "import sys\n"
        "class _BlockH5py:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'h5py' or fullname.startswith('h5py.'):\n"
        "            raise ImportError('blocked h5py')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockH5py())\n"
        "import phenocel.io\n"
        "assert 'h5py' not in sys.modules\n"
        "try:\n"
        f"    phenocel.io.load_h5ad({str(dummy)!r})\n"
        "except ImportError as exc:\n"
        "    assert 'phenocel[io]' in str(exc)\n"
        "    print('LAZY_H5PY_ERROR_OK')\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"STDOUT={proc.stdout}\nSTDERR={proc.stderr}"
    assert "LAZY_H5PY_ERROR_OK" in proc.stdout


@pytest.mark.skipif(not HAS_H5PY, reason="Requires optional [io] dependency h5py>=3.10")
def test_load_h5ad_modern_sparse_and_categorical(tmp_path: Path) -> None:
    import h5py

    h5_path = tmp_path / "modern_sparse.h5ad"
    with h5py.File(h5_path, "w") as fh:
        # CSR sparse matrix 2x4 with one NaN and one +inf
        x_grp = fh.create_group("X")
        x_grp.attrs["encoding-type"] = "csr_matrix"
        x_grp.attrs["shape"] = np.array([2, 4], dtype=np.int64)
        # Row 0: [1.5, NaN, 0.0, -2.0]; Row 1: [0.0, 2.0, +inf, 4.0]
        x_grp.create_dataset(
            "data",
            data=np.array([1.5, np.nan, -2.0, 2.0, np.inf, 4.0], dtype=np.float32),
        )
        x_grp.create_dataset("indices", data=np.array([0, 1, 3, 1, 2, 3], dtype=np.int32))
        x_grp.create_dataset("indptr", data=np.array([0, 3, 6], dtype=np.int32))

        obs = fh.create_group("obs")
        obs.attrs["_index"] = b"obs_id"
        obs.create_dataset("obs_id", data=np.array([b"pert_a", b"pert_b"]))
        cat = obs.create_group("cell_line")
        cat.create_dataset("categories", data=np.array([b"A549", b"K562"]))
        cat.create_dataset("codes", data=np.array([0, -1], dtype=np.int8))

        var = fh.create_group("var")
        var.attrs["_index"] = b"gene_id"
        # Columns 0 and 1 both resolve to CD274 (PDL1 + CD274) to test masked mean!
        var.create_dataset(
            "gene_id",
            data=np.array([b"PDL1", b"CD274", b"ENSG00000146648.19", b"MTOR"]),
        )

    loaded = load_h5ad(h5_path, duplicate_policy="mean")
    assert loaded.anndata_encoding == "modern"
    assert loaded.was_sparse is True
    assert loaded.obs_names == ("pert_a", "pert_b")
    assert loaded.obs_columns["cell_line"] == ["A549", None]
    assert loaded.var_genes == ("CD274", "EGFR", "MTOR")

    # Row 0 CD274: PDL1=1.5, CD274=NaN -> masked mean MUST be 1.5 (NOT 0.75!)
    assert loaded.matrix[0, 0] == pytest.approx(1.5, abs=1e-5)
    # Row 1 CD274: PDL1=0.0 (measured sparse zero), CD274=2.0 -> mean = 1.0
    assert loaded.matrix[1, 0] == pytest.approx(1.0, abs=1e-5)
    # Row 1 EGFR: +inf -> Tara NaN (NOT 0.0!)
    assert math.isnan(float(loaded.matrix[1, 1]))
    assert bool(loaded.measured_mask[1, 1]) is False
    assert loaded.nonfinite_audit.n_nan == 1
    assert loaded.nonfinite_audit.n_pos_inf == 1

    # Verify Windows file handle is cleanly closed (deletion must succeed without WinError 32).
    h5_path.unlink()
    assert not h5_path.exists()


@pytest.mark.skipif(not HAS_H5PY, reason="Requires optional [io] dependency h5py>=3.10")
def test_load_h5ad_legacy_v010_replogle_categories_and_inf_tara(tmp_path: Path) -> None:
    import h5py

    h5_path = tmp_path / "replogle_rpe1_legacy.h5ad"
    with h5py.File(h5_path, "w") as fh:
        mat = np.array(
            [
                [1.2, np.inf, -0.5],
                [0.0, -1.1, np.inf],
            ],
            dtype=np.float32,
        )
        fh.create_dataset("X", data=mat)
        layers = fh.create_group("layers")
        layers.create_dataset("lfc", data=mat * 2.0)

        obs = fh.create_group("obs")
        obs.create_dataset(
            "gene_transcript",
            data=np.array([b"1_MTOR_P1_ENSG00000198793", b"2_EGFR_P1_ENSG00000146648"]),
        )

        var = fh.create_group("var")
        var_cats = var.create_group("__categories")
        var_cats.create_dataset("gene_name", data=np.array([b"ATF3", b"CCL2", b"MLL"]))
        var.create_dataset("gene_name", data=np.array([2, 0, 1], dtype=np.int16))

    loaded = load_h5ad(h5_path, layer="lfc")
    assert loaded.anndata_encoding == "legacy_v010"
    assert loaded.layer_name == "layers/lfc"
    assert loaded.was_sparse is False
    # MLL -> KMT2A, ATF3 -> ATF3, CCL2 -> CCL2
    assert loaded.var_genes == ("KMT2A", "ATF3", "CCL2")
    assert loaded.matrix[0, 0] == pytest.approx(2.4, abs=1e-5)
    assert loaded.matrix[1, 0] == 0.0
    assert bool(loaded.measured_mask[1, 0]) is True
    # Both +inf entries (ATF3 row 0, CCL2 row 1) strictly reclassified to NaN, NEVER 0.0!
    assert math.isnan(float(loaded.matrix[0, 1]))
    assert math.isnan(float(loaded.matrix[1, 2]))
    assert bool(loaded.measured_mask[0, 1]) is False
    assert bool(loaded.measured_mask[1, 2]) is False
    assert loaded.nonfinite_audit.n_pos_inf == 2
    assert loaded.nonfinite_audit.affected_genes == {"ATF3": 1, "CCL2": 1}

    h5_path.unlink()
    assert not h5_path.exists()


def test_multi_perturbation_duplicate_report_linear_fc_warning_and_float32_overflow(
    tmp_path: Path,
) -> None:
    # Multi-perturbation cell-eval2 table with unique (target, feature) pairs and linear FC >= 0.
    ce_path = tmp_path / "linear_fc.csv"
    ce_path.write_text(
        "target,feature,fold_change,p_value,fdr\n"
        "PERT_A,EGFR,1.8,1e-5,1e-4\n"
        "PERT_B,EGFR,0.5,1e-4,1e-3\n"
        "PERT_A,MTOR,1e300,1e-9,1e-8\n",
        encoding="utf-8",
        newline="\n",
    )
    tbl = load_de_table(ce_path)
    # EGFR appears in 2 distinct perturbations -> NOT a within-perturbation duplicate!
    assert tbl.id_mapping_report.duplicate_genes_collapsed == {}
    # 1e300 overflows float32 -> reclassified strictly to NaN (Tara), never +inf or 0.0!
    mtor_j = tbl.genes.index("MTOR")
    assert math.isnan(float(tbl.lfc_matrix[0, mtor_j]))
    assert bool(tbl.measured_mask[0, mtor_j]) is False
    assert tbl.nonfinite_audit.n_pos_inf == 1
    assert any("linear fold-change" in w for w in tbl.warnings)


@pytest.mark.skipif(not HAS_H5PY, reason="Requires optional [io] dependency h5py>=3.10")
def test_load_h5ad_rejects_unsupported_sparse_encoding_and_bad_indptr(tmp_path: Path) -> None:
    import h5py

    bad_enc = tmp_path / "bad_coo.h5ad"
    with h5py.File(bad_enc, "w") as fh:
        x_grp = fh.create_group("X")
        x_grp.attrs["encoding-type"] = "coo_matrix"
        x_grp.attrs["shape"] = np.array([2, 2], dtype=np.int64)
        x_grp.create_dataset("data", data=np.array([1.0], dtype=np.float32))
        x_grp.create_dataset("indices", data=np.array([0], dtype=np.int32))
        x_grp.create_dataset("indptr", data=np.array([0, 1, 1], dtype=np.int32))
        obs = fh.create_group("obs")
        obs.create_dataset("_index", data=np.array([b"a", b"b"]))
        var = fh.create_group("var")
        var.create_dataset("_index", data=np.array([b"EGFR", b"MTOR"]))
    with pytest.raises(ValueError, match="Unsupported sparse"):
        load_h5ad(bad_enc)
    bad_enc.unlink()

    bad_ptr = tmp_path / "bad_indptr.h5ad"
    with h5py.File(bad_ptr, "w") as fh:
        x_grp = fh.create_group("X")
        x_grp.attrs["encoding-type"] = "csr_matrix"
        x_grp.attrs["shape"] = np.array([2, 2], dtype=np.int64)
        x_grp.create_dataset("data", data=np.array([1.0], dtype=np.float32))
        x_grp.create_dataset("indices", data=np.array([0], dtype=np.int32))
        x_grp.create_dataset("indptr", data=np.array([0, 1], dtype=np.int32))  # should be len 3
        obs = fh.create_group("obs")
        obs.create_dataset("_index", data=np.array([b"a", b"b"]))
        var = fh.create_group("var")
        var.create_dataset("_index", data=np.array([b"EGFR", b"MTOR"]))
    with pytest.raises(ValueError, match="Malformed csr_matrix"):
        load_h5ad(bad_ptr)
    bad_ptr.unlink()

