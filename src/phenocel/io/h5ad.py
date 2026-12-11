"""Strictly lazy ``h5py`` reader for modern and legacy AnnData ``.h5ad`` files.

Zero top-level imports of ``h5py``, ``scanpy``, ``anndata``, or ``pandas``.
Enforces the Tara rule: every non-finite entry (``NaN``, ``+inf``, ``-inf`` — e.g.
Replogle 2022 ``rpe1`` ``ATF3``/``CCL2``) is preserved as ``np.nan`` with
``measured_mask = False`` and recorded in ``NonFiniteAudit`` (NEVER imputed to ``0.0``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from phenocel.ids import AmbiguityPolicy, IdBridge, get_default_id_bridge
from phenocel.io.types import DuplicatePolicy, H5ADEncoding, LoadedH5AD, NonFiniteAudit
from phenocel.schemas import IdMappingReport


def _import_h5py() -> Any:
    """Lazily import ``h5py`` only when reading ``.h5ad`` files."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading .h5ad files requires the optional [io] dependency 'h5py>=3.10'. "
            'Install it via: pip install "phenocel[io]" '
            '(or uv run --with "h5py>=3.10" ...).'
        ) from exc
    return h5py


def _decode_str_scalar(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.bytes_):
        return val.tobytes().decode("utf-8", errors="replace")
    return str(val)


def _decode_str_array(raw: Any) -> list[str]:
    return [_decode_str_scalar(item) for item in raw]


def _read_anndata_column(group: Any, col_name: str, h5py_mod: Any) -> tuple[list[Any], bool]:
    """Read an AnnData ``obs``/``var`` column supporting modern and legacy 0.1.0 encodings.

    Returns ``(values, is_legacy_v010)``.
    """
    obj = group[col_name]

    # Modern AnnData >=0.8 categorical group: group[col] has "categories" and "codes".
    if isinstance(obj, h5py_mod.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_str_array(obj["categories"][:])
        codes = np.asarray(obj["codes"][:], dtype=np.int64).tolist()
        return [cats[c] if 0 <= c < len(cats) else None for c in codes], False

    # Modern AnnData nullable array group: group[col] has "values" and "mask".
    if isinstance(obj, h5py_mod.Group) and "values" in obj and "mask" in obj:
        raw_vals = obj["values"][:]
        mask = np.asarray(obj["mask"][:], dtype=np.bool_).tolist()
        out: list[Any] = []
        for item, is_null in zip(raw_vals, mask, strict=True):
            if is_null:
                out.append(None)
            elif isinstance(item, (bytes, np.bytes_)):
                out.append(_decode_str_scalar(item))
            elif isinstance(item, np.generic):
                out.append(item.item())
            else:
                out.append(item)
        return out, False

    # Legacy AnnData 0.1.0 categorical encoding: group["__categories"][col_name].
    if "__categories" in group and col_name in group["__categories"]:
        cats = _decode_str_array(group["__categories"][col_name][:])
        codes = np.asarray(obj[:], dtype=np.int64).tolist()
        return [cats[c] if 0 <= c < len(cats) else None for c in codes], True

    raw = obj[:]
    if raw.dtype.kind in ("S", "O", "U"):
        return _decode_str_array(raw), False
    return [item.item() if isinstance(item, np.generic) else item for item in raw], False


def _resolve_index_column(
    group: Any,
    h5py_mod: Any,
    *,
    preferred_col: str | None,
    fallback_candidates: Sequence[str],
) -> tuple[list[str], bool]:
    """Resolve obs/var index labels with safe ``bytes -> utf-8`` attribute decoding."""
    if preferred_col is not None:
        if preferred_col not in group:
            raise KeyError(
                f"Requested column {preferred_col!r} not found in HDF5 group "
                f"(available: {sorted(group.keys())})"
            )
        vals, is_legacy = _read_anndata_column(group, preferred_col, h5py_mod)
        return ["" if v is None else str(v) for v in vals], is_legacy

    if "_index" in group.attrs:
        attr_col = _decode_str_scalar(group.attrs["_index"])
        if attr_col in group:
            vals, is_legacy = _read_anndata_column(group, attr_col, h5py_mod)
            return ["" if v is None else str(v) for v in vals], is_legacy

    for cand in fallback_candidates:
        if cand in group and cand != "__categories":
            vals, is_legacy = _read_anndata_column(group, cand, h5py_mod)
            return ["" if v is None else str(v) for v in vals], is_legacy

    raise KeyError(
        f"Could not determine index column in HDF5 group (keys={sorted(group.keys())}); "
        "specify obs_col/var_col explicitly."
    )


def _read_matrix(
    obj: Any,
    h5py_mod: Any,
    *,
    max_dense_elements: int,
) -> tuple[NDArray[np.float32], bool]:
    """Read dense or CSR/CSC sparse HDF5 matrix into ``float32`` in pure NumPy."""
    if isinstance(obj, h5py_mod.Dataset):
        shape = obj.shape
        if len(shape) != 2:
            raise ValueError(f"Expected 2D matrix in .h5ad, got shape {shape}")
        if int(shape[0]) * int(shape[1]) > max_dense_elements:
            raise MemoryError(
                f"Matrix shape {shape} ({shape[0] * shape[1]:,} elements) exceeds "
                f"max_dense_elements={max_dense_elements:,}."
            )
        return np.asarray(obj[:], dtype=np.float32), False

    if isinstance(obj, h5py_mod.Group) and {"data", "indices", "indptr"} <= set(obj.keys()):
        enc_raw = obj.attrs.get("encoding-type", "csr_matrix")
        enc = _decode_str_scalar(enc_raw).lower()
        if enc not in ("csr_matrix", "csc_matrix"):
            raise ValueError(
                f"Unsupported sparse .h5ad encoding-type {enc!r}; "
                "expected 'csr_matrix' or 'csc_matrix'."
            )
        if "shape" not in obj.attrs:
            raise ValueError("Sparse matrix group in .h5ad is missing required 'shape' attribute")
        shape_arr = np.asarray(obj.attrs["shape"], dtype=np.int64)
        n_rows, n_cols = int(shape_arr[0]), int(shape_arr[1])
        if n_rows * n_cols > max_dense_elements:
            raise MemoryError(
                f"Sparse matrix shape {(n_rows, n_cols)} ({n_rows * n_cols:,} elements) "
                f"exceeds max_dense_elements={max_dense_elements:,}."
            )
        data = np.asarray(obj["data"][:], dtype=np.float32)
        indices = np.asarray(obj["indices"][:], dtype=np.int64)
        indptr = np.asarray(obj["indptr"][:], dtype=np.int64)

        expected_indptr = (n_cols + 1) if enc == "csc_matrix" else (n_rows + 1)
        if len(indptr) != expected_indptr:
            raise ValueError(
                f"Malformed {enc} in .h5ad: len(indptr)={len(indptr)} != {expected_indptr} "
                f"for shape {(n_rows, n_cols)}."
            )

        dense = np.zeros((n_rows, n_cols), dtype=np.float32)
        if enc == "csc_matrix":
            for col in range(n_cols):
                start, end = int(indptr[col]), int(indptr[col + 1])
                if start < end:
                    dense[indices[start:end], col] = data[start:end]
        else:
            for row in range(n_rows):
                start, end = int(indptr[row]), int(indptr[row + 1])
                if start < end:
                    dense[row, indices[start:end]] = data[start:end]
        return dense, True

    raise ValueError(f"Unsupported .h5ad matrix HDF5 object type: {type(obj).__name__}")


def load_h5ad(
    path: str | Path,
    *,
    layer: str | None = None,
    obs_col: str | None = None,
    var_col: str | None = None,
    obs_metadata_cols: Sequence[str] | None = None,
    var_metadata_cols: Sequence[str] | None = None,
    normalize_ids: bool = True,
    bridge: IdBridge | None = None,
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    duplicate_policy: DuplicatePolicy = "mean",
    max_dense_elements: int = 100_000_000,
) -> LoadedH5AD:
    """Read an AnnData ``.h5ad`` file using strictly lazy ``h5py`` and Tara rules.

    Guarantees strict ``with h5py.File(...)`` handle closure on Windows, decodes
    legacy ``0.1.0`` ``__categories`` and modern AnnData categorical/nullable columns,
    and reclassifies every non-finite value (``NaN``, ``+inf``, ``-inf``) strictly to
    ``np.nan`` (``measured_mask = False``) with full ``NonFiniteAudit`` tracking.
    """
    h5py = _import_h5py()
    file_path = Path(path)

    is_legacy = False
    obs_meta: dict[str, list[Any]] = {}
    var_meta: dict[str, list[Any]] = {}

    with h5py.File(file_path, "r") as fh:
        if layer is None:
            if "X" not in fh:
                raise KeyError(f".h5ad file {file_path.name} does not contain 'X'")
            mat_obj = fh["X"]
            layer_name = "X"
        else:
            if "layers" not in fh or layer not in fh["layers"]:
                raise KeyError(f"Layer {layer!r} not found in {file_path.name}")
            mat_obj = fh["layers"][layer]
            layer_name = f"layers/{layer}"

        raw_mat, was_sparse = _read_matrix(
            mat_obj,
            h5py,
            max_dense_elements=max_dense_elements,
        )

        if "obs" not in fh or "var" not in fh:
            raise KeyError(f".h5ad file {file_path.name} must contain 'obs' and 'var' groups")

        obs_group = fh["obs"]
        var_group = fh["var"]
        if "__categories" in obs_group or "__categories" in var_group:
            is_legacy = True

        obs_names_list, obs_leg = _resolve_index_column(
            obs_group,
            h5py,
            preferred_col=obs_col,
            fallback_candidates=("_index", "index", "gene_transcript", "perturbation", "obs_names"),
        )
        var_names_list, var_leg = _resolve_index_column(
            var_group,
            h5py,
            preferred_col=var_col,
            fallback_candidates=("gene_name", "_index", "index", "gene_id", "gene_symbols"),
        )
        is_legacy = is_legacy or obs_leg or var_leg

        req_obs_cols = (
            list(obs_metadata_cols)
            if obs_metadata_cols is not None
            else [k for k in sorted(obs_group.keys()) if k != "__categories"]
        )
        for col in req_obs_cols:
            if col not in obs_group:
                raise KeyError(f"obs metadata column {col!r} not found in {file_path.name}")
            vals, col_leg = _read_anndata_column(obs_group, col, h5py)
            obs_meta[col] = vals
            is_legacy = is_legacy or col_leg

        req_var_cols = (
            list(var_metadata_cols)
            if var_metadata_cols is not None
            else [k for k in sorted(var_group.keys()) if k != "__categories"]
        )
        for col in req_var_cols:
            if col not in var_group:
                raise KeyError(f"var metadata column {col!r} not found in {file_path.name}")
            vals, col_leg = _read_anndata_column(var_group, col, h5py)
            var_meta[col] = vals
            is_legacy = is_legacy or col_leg

    n_obs, n_var = raw_mat.shape
    if len(obs_names_list) != n_obs or len(var_names_list) != n_var:
        raise ValueError(
            f"Shape mismatch in {file_path.name}: matrix={raw_mat.shape}, "
            f"obs={len(obs_names_list)}, var={len(var_names_list)}"
        )

    warnings: list[str] = []
    if normalize_ids:
        active_bridge = bridge or get_default_id_bridge()
        entries, id_report = active_bridge.resolve_many(
            var_names_list,
            ambiguity_policy=ambiguity_policy,
        )
        canon_per_col: list[str | None] = [e.hgnc_symbol for e in entries]
        if id_report.n_ambiguous > 0:
            warnings.append(
                f"{id_report.n_ambiguous} ambiguous var gene ID(s) excluded under "
                f"policy={ambiguity_policy!r}."
            )
        if id_report.n_unresolved > 0:
            warnings.append(f"{id_report.n_unresolved} unresolved var gene ID(s) excluded.")
    else:
        canon_per_col = [v.strip().upper() or None for v in var_names_list]
        n_ok = sum(1 for c in canon_per_col if c is not None)
        n_miss = len(canon_per_col) - n_ok
        counts = Counter(c for c in canon_per_col if c is not None)
        id_report = IdMappingReport(
            input_namespace="raw",
            n_input=len(var_names_list),
            n_resolved_exact=n_ok,
            n_unresolved=n_miss,
            unresolved_ids=["<blank>"] * n_miss,
            duplicate_genes_collapsed={k: v for k, v in sorted(counts.items()) if v > 1},
        )

    # Tara non-finite audit using canonical HGNC keys when resolved (falling back to raw
    # uppercase var_name for unresolved/ambiguous columns) for cross-reader consistency.
    nan_mask = np.isnan(raw_mat)
    pos_inf_mask = np.isposinf(raw_mat)
    neg_inf_mask = np.isneginf(raw_mat)
    bad_mask = nan_mask | pos_inf_mask | neg_inf_mask

    n_nan = int(nan_mask.sum())
    n_pos_inf = int(pos_inf_mask.sum())
    n_neg_inf = int(neg_inf_mask.sum())
    n_bad = int(bad_mask.sum())
    affected_genes: dict[str, int] = {}
    if n_bad > 0:
        for col_j in np.flatnonzero(bad_mask.any(axis=0)).tolist():
            g_label = (
                canon_per_col[col_j]
                or var_names_list[col_j].strip().upper()
                or f"COL_{col_j}"
            )
            affected_genes[g_label] = affected_genes.get(g_label, 0) + int(
                bad_mask[:, col_j].sum()
            )
        sanitized = np.where(bad_mask, np.nan, raw_mat).astype(np.float32, copy=False)
    else:
        sanitized = raw_mat.astype(np.float32, copy=False)

    if n_bad > 0:
        warnings.append(
            f"Tara audit: {n_bad} non-finite entry/entries "
            f"(nan={n_nan}, +inf={n_pos_inf}, -inf={n_neg_inf}) reclassified strictly to "
            "not_measured (NaN), never 0.0."
        )

    # Group columns by canonical gene symbol and apply masked duplicate collapsing.
    gene_groups: dict[str, list[int]] = {}
    gene_order: list[str] = []
    for col_j, sym in enumerate(canon_per_col):
        if sym is None:
            continue
        if sym not in gene_groups:
            gene_order.append(sym)
            gene_groups[sym] = []
        gene_groups[sym].append(col_j)

    dup_genes = [sym for sym in gene_order if len(gene_groups[sym]) > 1]
    if dup_genes and duplicate_policy == "error":
        raise ValueError(
            f"Duplicate canonical var genes detected in {file_path.name}: {dup_genes[:10]}"
        )

    out_mat = np.full((n_obs, len(gene_order)), np.nan, dtype=np.float32)
    for out_j, sym in enumerate(gene_order):
        cols = gene_groups[sym]
        if len(cols) == 1:
            out_mat[:, out_j] = sanitized[:, cols[0]]
            continue

        block = sanitized[:, cols]  # (n_obs, k)
        finite = np.isfinite(block)
        if duplicate_policy == "first":
            has_any = finite.any(axis=1)
            first_idx = np.argmax(finite, axis=1)
            rows_any = np.flatnonzero(has_any)
            out_mat[rows_any, out_j] = block[rows_any, first_idx[rows_any]]
        elif duplicate_policy == "max_abs_stat":
            abs_block = np.where(finite, np.abs(block), -1.0)
            best_idx = np.argmax(abs_block, axis=1)
            has_any = finite.any(axis=1)
            rows_any = np.flatnonzero(has_any)
            out_mat[rows_any, out_j] = block[rows_any, best_idx[rows_any]]
        else:
            # Masked mean strictly over finite measured values (never NaN -> 0.0).
            valid_counts = finite.sum(axis=1)
            safe_sum = np.where(finite, block, 0.0).sum(axis=1)
            has_any = valid_counts > 0
            out_mat[has_any, out_j] = (safe_sum[has_any] / valid_counts[has_any]).astype(
                np.float32
            )

    if dup_genes:
        warnings.append(
            f"Collapsed {len(dup_genes)} duplicate canonical var gene(s) using "
            f"duplicate_policy={duplicate_policy!r}."
        )

    encoding: H5ADEncoding = "legacy_v010" if is_legacy else "modern"
    audit = NonFiniteAudit(
        n_total_entries=int(raw_mat.size),
        n_nan=n_nan,
        n_pos_inf=n_pos_inf,
        n_neg_inf=n_neg_inf,
        n_reclassified_to_not_measured=n_bad,
        affected_genes=dict(sorted(affected_genes.items())),
    )

    return LoadedH5AD(
        matrix=out_mat,
        measured_mask=np.isfinite(out_mat),
        layer_name=layer_name,
        obs_names=tuple(obs_names_list),
        var_names_raw=tuple(var_names_list),
        var_genes=tuple(gene_order),
        obs_columns=obs_meta,
        var_columns=var_meta,
        anndata_encoding=encoding,
        was_sparse=was_sparse,
        id_mapping_report=id_report,
        nonfinite_audit=audit,
        warnings=tuple(warnings),
    )


__all__ = ["load_h5ad"]
