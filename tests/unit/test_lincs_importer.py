"""Unit tests for ``phenocel.packs.lincs_importer`` (offline, GEO mock, Tara, GCTX)."""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path

import httpx
import numpy as np
import pytest

from phenocel.ids.bridge import get_default_id_bridge
from phenocel.packs.lincs_importer import (
    LINCS_EVIDENCE_TIER,
    LINCS_LICENSE_TIER,
    LincsImportConfig,
    _read_gctx_chunked,
    decompress_gzip_to_disk,
    import_lincs_from_geo,
    import_lincs_from_local_files,
    parse_lincs_dose_um,
)
from phenocel.packs.manifest import verify_pack_integrity

# Real human Entrez IDs present in bundled commercial-safe HGNC bridge:
# 7157=TP53, 1956=EGFR, 2475=MTOR, 1026=CDKN1A
_SAMPLE_GENE_INFO = (
    "pr_gene_id\tpr_gene_symbol\tpr_is_lm\tpr_is_bing\n"
    "7157\tTP53\t1\t1\n"
    "1956\tEGFR\t1\t1\n"
    "2475\tMTOR\t0\t1\n"
    "1026\tCDKN1A\t0\t0\n"
)

_SAMPLE_SIG_INFO = (
    "sig_id\tpert_id\tpert_iname\tpert_type\tcell_id\tpert_idose\tpert_dose\tpert_dose_unit\tpert_itime\n"
    "SIG_CP_1\tBRD-A001\terlotinib\ttrt_cp\tA549\t500 nM\t500\tnM\t24 h\n"
    "SIG_CP_2\tBRD-A002\trapamycin\ttrt_cp\tMCF7\t10 uM\t10\tuM\t24 h\n"
    "SIG_CP_3\tBRD-A003\tunknown_dose\ttrt_cp\tA549\t-666\t-666\t-666\t6 h\n"
    "SIG_SH_1\tTRCN001\tTP53\ttrt_sh\tA549\t-666\t-666\t-666\t96 h\n"
)

_SAMPLE_PERT_INFO = (
    "pert_id\tcanonical_smiles\tinchi_key\n"
    "BRD-A001\tCOCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC\tAAKJLRODVIANHI-UHFFFAOYSA-N\n"
    "BRD-A002\t-666\t-666\n"
)

# Gene x Signature tabular Level 5 matrix containing finite values, 0.0, NA, inf, and f16 overflow.
_SAMPLE_TABULAR_MATRIX = (
    "gene_id\tSIG_CP_1\tSIG_CP_2\tSIG_CP_3\tSIG_SH_1\n"
    "7157\t1.5\t-2.25\t0.0\t-4.0\n"
    "1956\t-3.0\tNA\tinf\t0.5\n"
    "2475\t999999.0\t0.75\t-inf\t1.25\n"
    "1026\t0.25\t-0.5\t\t2.0\n"
)


def _write_lincs_fixture_files(base_dir: Path, *, gzip_all: bool = False) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "gene_info": ("gene_info.txt", _SAMPLE_GENE_INFO),
        "sig_info": ("sig_info.txt", _SAMPLE_SIG_INFO),
        "pert_info": ("pert_info.txt", _SAMPLE_PERT_INFO),
        "matrix": ("level5.tsv", _SAMPLE_TABULAR_MATRIX),
    }
    paths: dict[str, Path] = {}
    for key, (fname, content) in specs.items():
        if gzip_all:
            fpath = base_dir / f"{fname}.gz"
            with gzip.open(fpath, "wt", encoding="utf-8", newline="\n") as gz:
                gz.write(content)
        else:
            fpath = base_dir / fname
            fpath.write_text(content, encoding="utf-8", newline="\n")
        paths[key] = fpath
    return paths


def test_parse_lincs_dose_um_conversions_and_sentinels() -> None:
    """Dose parser handles nM/uM/µM/mM and maps sentinels or non-molar units to None."""
    assert parse_lincs_dose_um(pert_dose="500", pert_dose_unit="nM") == pytest.approx(0.5)
    assert parse_lincs_dose_um(pert_dose="10", pert_dose_unit="uM") == pytest.approx(10.0)
    assert parse_lincs_dose_um(pert_idose="2.5 µM") == pytest.approx(2.5)
    assert parse_lincs_dose_um(pert_idose="0.01 mM") == pytest.approx(10.0)
    assert parse_lincs_dose_um(pert_idose="-666", pert_dose="-666", pert_dose_unit="-666") is None
    assert parse_lincs_dose_um(pert_idose="10 ug/ml") is None
    assert parse_lincs_dose_um(pert_dose="0", pert_dose_unit="uM") is None


def test_lincs_local_tabular_import_prefilters_tara_and_immutable_license(tmp_path: Path) -> None:
    """Local tabular import checks pre-filters, Tara NaN!=0.0, Entrez IDs, and local_import_only."""
    # Immutable licensing: config must not expose any license_tier override.
    assert not hasattr(LincsImportConfig(), "license_tier")
    assert LINCS_LICENSE_TIER == "local_import_only"
    assert LINCS_EVIDENCE_TIER == "experimental_direct"

    files = _write_lincs_fixture_files(tmp_path / "inputs", gzip_all=True)
    out_dir = tmp_path / "pack_out"

    cfg = LincsImportConfig(
        accession="GSE92742",
        pack_id="lincs_cp_test",
        version="v1.0",
        pert_types=("trt_cp",),  # excludes SIG_SH_1
        landmark_only=False,
        overwrite=True,
    )
    res = import_lincs_from_local_files(
        matrix_path=files["matrix"],
        gene_info_path=files["gene_info"],
        sig_info_path=files["sig_info"],
        pert_info_path=files["pert_info"],
        output_dir=out_dir,
        config=cfg,
        id_bridge=get_default_id_bridge(),
    )

    assert res.manifest.license_tier == "local_import_only"
    assert res.manifest.evidence_tier == "experimental_direct"
    assert res.manifest.n_perturbations == 3  # SIG_SH_1 pre-filtered out
    assert res.manifest.n_genes == 4
    assert res.manifest.cell_lines == ["A549", "MCF7"]
    assert res.manifest.doses_um == [0.5, 10.0]
    assert verify_pack_integrity(res.pack_dir, full_sha256=True).ok

    # Check Tara preservation in saved gene_de.npy:
    # row 0 = SIG_CP_1: TP53=1.5, EGFR=-3.0, MTOR=overflow->NaN, CDKN1A=0.25
    # row 1 = SIG_CP_2: TP53=-2.25, EGFR=NA->NaN, MTOR=0.75, CDKN1A=-0.5
    # row 2 = SIG_CP_3: TP53=0.0 (measured zero!), EGFR=inf->NaN, MTOR=-inf->NaN, CDKN1A=blank->NaN
    gene_de = np.load(res.pack_dir / "layers" / "gene_de.npy")
    assert gene_de.dtype == np.float16
    assert gene_de.shape == (3, 4)
    assert np.isnan(gene_de[0, 2])  # overflow -> NaN
    assert np.isnan(gene_de[1, 1])  # NA -> NaN
    assert np.isfinite(gene_de[2, 0]) and float(gene_de[2, 0]) == 0.0  # measured 0.0 preserved!
    assert np.isnan(gene_de[2, 1])  # +inf -> NaN
    assert np.isnan(gene_de[2, 2])  # -inf -> NaN
    assert np.isnan(gene_de[2, 3])  # blank -> NaN

    # Test cell_ids + max_signatures + landmark_only pre-filters
    cfg_sub = LincsImportConfig(
        pack_id="lincs_lm_a549",
        version="v1.0",
        pert_types=("trt_cp",),
        cell_ids=("A549",),
        max_signatures=1,
        landmark_only=True,
        overwrite=True,
    )
    res_sub = import_lincs_from_local_files(
        matrix_path=files["matrix"],
        gene_info_path=files["gene_info"],
        sig_info_path=files["sig_info"],
        output_dir=tmp_path / "pack_sub",
        config=cfg_sub,
        id_bridge=get_default_id_bridge(),
    )
    assert res_sub.manifest.n_perturbations == 1
    assert res_sub.manifest.n_genes == 2  # only TP53 + EGFR (is_lm=1)
    assert res_sub.manifest.cell_lines == ["A549"]


def test_import_lincs_from_geo_mock_transport_and_streaming_gz(tmp_path: Path) -> None:
    """import_lincs_from_geo downloads via lazy httpx MockTransport and compiles local pack."""
    gz_payloads = {
        "/gene_info.txt.gz": gzip.compress(_SAMPLE_GENE_INFO.encode("utf-8")),
        "/sig_info.txt.gz": gzip.compress(_SAMPLE_SIG_INFO.encode("utf-8")),
        "/pert_info.txt.gz": gzip.compress(_SAMPLE_PERT_INFO.encode("utf-8")),
        "/level5.tsv.gz": gzip.compress(_SAMPLE_TABULAR_MATRIX.encode("utf-8")),
    }
    requested_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        body = gz_payloads.get(request.url.path)
        if body is None:
            return httpx.Response(404, text="not found")
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(_handler)
    base_url = "https://geo.mock.local"
    res = import_lincs_from_geo(
        output_dir=tmp_path / "geo_pack",
        staging_dir=tmp_path / "staging",
        config=LincsImportConfig(pack_id="lincs_geo_mock", version="v1.0", overwrite=True),
        source_urls={
            "gene_info": f"{base_url}/gene_info.txt.gz",
            "sig_info": f"{base_url}/sig_info.txt.gz",
            "pert_info": f"{base_url}/pert_info.txt.gz",
            "matrix": f"{base_url}/level5.tsv.gz",
        },
        transport=transport,
        id_bridge=get_default_id_bridge(),
    )

    assert len(requested_paths) == 4
    assert res.manifest.license_tier == "local_import_only"
    assert res.manifest.evidence_tier == "experimental_direct"
    assert res.manifest.n_perturbations == 3
    assert verify_pack_integrity(res.pack_dir, full_sha256=True).ok


def test_gctx_missing_h5py_raises_clear_io_extra_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When h5py is absent, GCTX reading raises ImportError mentioning phenocel[io]."""
    monkeypatch.setitem(__import__("sys").modules, "h5py", None)
    dummy = tmp_path / "fake.gctx"
    dummy.write_bytes(b"not-used")
    with pytest.raises(ImportError, match=r"phenocel\[io\]"):
        _read_gctx_chunked(dummy, ["SIG_1"], ["7157"])


@pytest.mark.skipif(
    importlib.util.find_spec("h5py") is None,
    reason="h5py optional [io] not installed",
)
def test_gctx_chunked_gz_streaming_and_square_matrix_orientation(tmp_path: Path) -> None:
    """Tests chunked GCTX reading, .gctx.gz streaming decompression, and square GCTX 1.0 layout."""
    import h5py

    # Square 4x4 matrix (n_cols == n_rows == 4) with strictly asymmetric entries so any
    # transpose bug is immediately caught:
    # GCTX 1.0 HDF5 convention: axis 0 = signatures (COL), axis 1 = genes (ROW).
    sig_ids = ["SIG_CP_1", "SIG_CP_2", "SIG_CP_3", "SIG_SH_1"]
    gene_ids = ["7157", "1956", "2475", "1026"]
    # entry (s, g) = (s + 1) * 10.0 + (g + 1) except (0, 2) = inf (Tara -> NaN) and (2, 0) = 0.0
    mat = np.array(
        [
            [11.0, 12.0, np.inf, 14.0],
            [21.0, 22.0, 23.0, 24.0],
            [0.0, 32.0, 33.0, 34.0],
            [41.0, 42.0, 43.0, 44.0],
        ],
        dtype=np.float32,
    )

    gctx_raw = tmp_path / "square.gctx"
    with h5py.File(gctx_raw, "w") as hf:
        hf.create_dataset("/0/META/ROW/id", data=np.asarray(gene_ids, dtype="S"))
        hf.create_dataset("/0/META/COL/id", data=np.asarray(sig_ids, dtype="S"))
        hf.create_dataset("/0/DATA/0/matrix", data=mat)

    # Compress to .gctx.gz to test streaming gzip decompression on disk
    gctx_gz = tmp_path / "square.gctx.gz"
    with gctx_raw.open("rb") as src, gzip.open(gctx_gz, "wb") as dst:
        dst.write(src.read())

    # Also test decompress_gzip_to_disk directly
    unpacked = decompress_gzip_to_disk(gctx_gz, tmp_path / "unpacked.gctx", chunk_bytes=128)
    assert unpacked.read_bytes() == gctx_raw.read_bytes()

    files = _write_lincs_fixture_files(tmp_path / "meta")
    res = import_lincs_from_local_files(
        matrix_path=gctx_gz,
        gene_info_path=files["gene_info"],
        sig_info_path=files["sig_info"],
        pert_info_path=files["pert_info"],
        output_dir=tmp_path / "gctx_pack",
        config=LincsImportConfig(
            pack_id="lincs_square_gctx",
            version="v1.0",
            pert_types=("trt_cp",),
            chunk_size=2,  # forces multiple chunks over 3 selected signatures
            overwrite=True,
        ),
        id_bridge=get_default_id_bridge(),
    )

    assert res.manifest.license_tier == "local_import_only"
    assert res.manifest.evidence_tier == "experimental_direct"
    assert res.manifest.n_perturbations == 3
    assert res.manifest.n_genes == 4

    loaded = np.load(res.pack_dir / "layers" / "gene_de.npy")
    assert loaded.dtype == np.float16
    assert loaded.shape == (3, 4)
    # Verify exact non-transposed GCTX 1.0 values (axis 0 = sig, axis 1 = gene):
    assert float(loaded[0, 0]) == pytest.approx(11.0)
    assert float(loaded[0, 1]) == pytest.approx(12.0)  # would be 21.0 if wrongly transposed!
    assert np.isnan(loaded[0, 2])  # +inf -> NaN (Tara)
    assert float(loaded[1, 0]) == pytest.approx(21.0)  # would be 12.0 if wrongly transposed!
    assert float(loaded[2, 0]) == pytest.approx(0.0)  # measured 0.0 preserved!
    assert float(loaded[2, 3]) == pytest.approx(34.0)


def test_lincs_unresolved_duplicate_symbol_dedup_and_symbol_namespace(tmp_path: Path) -> None:
    """WARN-1: two unresolved pr_gene_id sharing pr_gene_symbol deduplicate cleanly."""
    gene_info = (
        "pr_gene_id\tpr_gene_symbol\tpr_is_lm\tpr_is_bing\n"
        "7157\tTP53\t1\t1\n"
        "99999901\tnovel_unmapped_x\t0\t0\n"
        "99999902\tNOVEL_UNMAPPED_X\t1\t1\n"
    )
    sig_info = (
        "sig_id\tpert_id\tpert_iname\tpert_type\tcell_id\tpert_dose\tpert_dose_unit\n"
        "SIG_U1\tBRD-U1\tcompound_u\ttrt_cp\tA549\t1.0\tuM\n"
    )
    matrix = (
        "gene_id\tSIG_U1\n"
        "7157\t1.25\n"
        "99999901\t-9.0\n"
        "99999902\t3.5\n"
    )
    base = tmp_path / "unresolved_dup"
    base.mkdir()
    (base / "gene_info.txt").write_text(gene_info, encoding="utf-8", newline="\n")
    (base / "sig_info.txt").write_text(sig_info, encoding="utf-8", newline="\n")
    (base / "matrix.tsv").write_text(matrix, encoding="utf-8", newline="\n")

    res = import_lincs_from_local_files(
        matrix_path=base / "matrix.tsv",
        gene_info_path=base / "gene_info.txt",
        sig_info_path=base / "sig_info.txt",
        output_dir=tmp_path / "out_unresolved",
        config=LincsImportConfig(pack_id="lincs_unres", version="v1.0", overwrite=True),
        id_bridge=get_default_id_bridge(),
    )

    assert res.manifest.n_genes == 2
    assert res.manifest.license_tier == "local_import_only"
    loaded = np.load(res.pack_dir / "layers" / "gene_de.npy")
    # Landmark row (99999902 -> 3.5) wins over inferred duplicate (99999901 -> -9.0)
    assert float(loaded[0, 0]) == pytest.approx(1.25)
    assert float(loaded[0, 1]) == pytest.approx(3.5)
