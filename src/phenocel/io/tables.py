"""Bioinformatic discrete-signature and DE-table readers with strict Tara semantics.

Supports ``DESeq2``, ``edgeR``, ``limma``, ``scanpy.tl.rank_genes_groups``,
``ArcInstitute/cell-eval2`` (unthresholded DE contract), and generic tables across
CSV, TSV, gzipped CSV/TSV, and Parquet without importing ``pandas`` or ``scanpy``.
"""

from __future__ import annotations

import csv
import gzip
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from phenocel.ids import AmbiguityPolicy, IdBridge, get_default_id_bridge
from phenocel.io.types import (
    DEFormat,
    DuplicatePolicy,
    LoadedDETable,
    LoadedSignature,
    NonFiniteAudit,
)
from phenocel.schemas import IdMappingReport

_FLOAT32_MAX: float = float(np.finfo(np.float32).max)
_MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "null", "none", "."})
_POS_INF_TOKENS: frozenset[str] = frozenset({"inf", "+inf", "infinity", "+infinity"})
_NEG_INF_TOKENS: frozenset[str] = frozenset({"-inf", "-infinity"})

_GENE_COL_CANDIDATES: tuple[str, ...] = (
    "feature",
    "names",
    "gene",
    "gene_symbol",
    "hgnc_symbol",
    "gene_name",
    "symbol",
    "gene_id",
    "ensembl_id",
    "ensembl_gene_id",
    "id",
    "unnamed: 0",
    "",
)
_PERT_COL_CANDIDATES: tuple[str, ...] = (
    "target",
    "perturbation",
    "perturbation_id",
    "group",
    "condition",
    "pert",
)
_LFC_COL_CANDIDATES: tuple[str, ...] = (
    "log2foldchange",
    "log2_fold_change",
    "fold_change",
    "logfoldchanges",
    "logfc",
    "log2fc",
    "log_fc",
    "lfc",
    "effect_size",
)
_STAT_COL_CANDIDATES: tuple[str, ...] = (
    "stat",
    "t",
    "scores",
    "score",
    "wald_stat",
    "z_score",
    "zscore",
    "lr",
    "f",
)
_PADJ_COL_CANDIDATES: tuple[str, ...] = (
    "padj",
    "adj.p.val",
    "fdr",
    "pvals_adj",
    "p_adj",
    "q_value",
    "qvalue",
    "bh_fdr",
    "pvalue",
    "p_value",
    "p.value",
    "pvals",
)


def _parse_float_tara(
    value: Any,
) -> tuple[float | None, Literal["finite", "nan", "pos_inf", "neg_inf"]]:
    """Parse a scalar float strictly: missing/NaN/±inf -> ``(None, category)``, never ``0.0``."""
    if value is None or isinstance(value, bool):
        return None, "nan"
    if isinstance(value, (int, float, np.floating, np.integer)):
        fval = float(value)
        if math.isnan(fval):
            return None, "nan"
        if math.isinf(fval):
            return None, ("pos_inf" if fval > 0 else "neg_inf")
        return fval, "finite"

    raw = str(value).strip()
    low = raw.lower()
    if low in _MISSING_TOKENS:
        return None, "nan"
    if low in _POS_INF_TOKENS:
        return None, "pos_inf"
    if low in _NEG_INF_TOKENS:
        return None, "neg_inf"
    try:
        fval = float(raw)
    except ValueError:
        return None, "nan"
    if math.isnan(fval):
        return None, "nan"
    if math.isinf(fval):
        return None, ("pos_inf" if fval > 0 else "neg_inf")
    return fval, "finite"


def detect_de_format(columns: Sequence[str]) -> DEFormat:
    """Deterministically detect tabular DE schema from column names."""
    lowered = {col.strip().lower() for col in columns}

    has_pert = bool(lowered & {"target", "perturbation", "perturbation_id", "pert", "condition"})
    has_feature = bool(lowered & {"feature", "gene", "gene_name", "gene_symbol"})
    has_ce_lfc = bool(lowered & {"fold_change", "log2_fold_change", "log2foldchange", "lfc"})
    has_ce_p = bool(lowered & {"p_value", "pvalue", "fdr", "padj"})
    if has_pert and has_feature and has_ce_lfc and has_ce_p:
        return "cell_eval2"

    if "log2foldchange" in lowered and bool(
        lowered & {"padj", "pvalue", "stat", "basemean", "lfcse"}
    ):
        return "deseq2"

    if "logfc" in lowered and bool(lowered & {"adj.p.val", "p.value", "aveexpr", "b"}):
        return "limma"

    if "logfc" in lowered and bool(lowered & {"fdr", "pvalue", "lr", "logcpm"}):
        return "edger"

    if "names" in lowered and "logfoldchanges" in lowered and bool(
        lowered & {"pvals_adj", "pvals", "scores"}
    ):
        return "scanpy"

    return "generic"


def _find_column(
    columns: Sequence[str],
    candidates: Sequence[str],
    override: str | None = None,
) -> str | None:
    if override is not None:
        if override in columns:
            return override
        lower_map = {c.strip().lower(): c for c in columns}
        if override.strip().lower() in lower_map:
            return lower_map[override.strip().lower()]
        raise ValueError(f"Requested column {override!r} not found in columns {list(columns)}")

    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _read_tabular_rows(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read CSV, TSV, gzipped CSV/TSV, or Parquet into ``(columns, rows)`` without pandas."""
    name_low = path.name.lower()
    if name_low.endswith(".parquet") or name_low.endswith(".pq"):
        table = pq.read_table(path)
        cols = list(table.column_names)
        rows = table.to_pylist()
        return cols, rows

    is_gz = name_low.endswith(".gz")
    stem_low = name_low[:-3] if is_gz else name_low
    delimiter = "\t" if stem_low.endswith((".tsv", ".txt", ".tab")) else ","

    def _load_text(handle: Any) -> tuple[list[str], list[dict[str, Any]]]:
        sample = handle.read(4096)
        handle.seek(0)
        detected_delim = delimiter
        first_line = sample.splitlines()[0] if sample else ""
        if not stem_low.endswith((".tsv", ".txt", ".tab", ".csv")):
            detected_delim = "\t" if sample.count("\t") > sample.count(",") else ","
        elif stem_low.endswith(".csv") and "\t" in first_line and "," not in first_line:
            detected_delim = "\t"

        reader = csv.DictReader(handle, delimiter=detected_delim)
        if reader.fieldnames is None:
            raise ValueError(f"Tabular file {path} has no header row")
        fieldnames = [str(f) for f in reader.fieldnames]
        rows_out = [dict(row) for row in reader]
        return fieldnames, rows_out

    if is_gz:
        with gzip.open(path, mode="rt", encoding="utf-8-sig", newline="") as fh:
            return _load_text(fh)
    with path.open(mode="r", encoding="utf-8-sig", newline="") as fh:
        return _load_text(fh)


def load_discrete_signature(
    up_genes: Sequence[str | int],
    down_genes: Sequence[str | int],
    *,
    normalize_ids: bool = True,
    bridge: IdBridge | None = None,
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
) -> LoadedSignature:
    """Load and normalize discrete ``up_genes`` / ``down_genes`` lists with ID audit."""
    active_bridge = bridge or (get_default_id_bridge() if normalize_ids else None)
    all_inputs: list[str | int] = [*up_genes, *down_genes]
    n_up_raw = len(up_genes)
    warnings: list[str] = []

    if normalize_ids and active_bridge is not None:
        entries, report = active_bridge.resolve_many(
            all_inputs,
            ambiguity_policy=ambiguity_policy,
        )
        up_resolved = [
            e.hgnc_symbol for e in entries[:n_up_raw] if e.hgnc_symbol is not None
        ]
        down_resolved = [
            e.hgnc_symbol for e in entries[n_up_raw:] if e.hgnc_symbol is not None
        ]
        if report.n_ambiguous > 0:
            warnings.append(
                f"{report.n_ambiguous} ambiguous gene identifier(s) excluded under "
                f"policy={ambiguity_policy!r}."
            )
        if report.n_unresolved > 0:
            warnings.append(f"{report.n_unresolved} unresolved gene identifier(s) excluded.")
    else:
        up_resolved = [str(g).strip().upper() for g in up_genes if str(g).strip()]
        down_resolved = [str(g).strip().upper() for g in down_genes if str(g).strip()]
        n_clean = len(up_resolved) + len(down_resolved)
        n_blank = len(all_inputs) - n_clean
        counts = Counter(up_resolved + down_resolved)
        report = IdMappingReport(
            input_namespace="raw",
            n_input=len(all_inputs),
            n_resolved_exact=n_clean,
            n_unresolved=n_blank,
            unresolved_ids=["<blank>"] * n_blank,
            duplicate_genes_collapsed={k: v for k, v in sorted(counts.items()) if v > 1},
        )

    up_dedup = list(dict.fromkeys(up_resolved))
    down_dedup = list(dict.fromkeys(down_resolved))
    conflicts = sorted(set(up_dedup) & set(down_dedup))
    if conflicts:
        conflict_set = set(conflicts)
        up_dedup = [g for g in up_dedup if g not in conflict_set]
        down_dedup = [g for g in down_dedup if g not in conflict_set]
        warnings.append(
            f"{len(conflicts)} conflicting gene(s) appeared in both up_genes and "
            "down_genes and were excluded as not_measured."
        )

    all_genes = tuple(dict.fromkeys([*up_dedup, *down_dedup]))
    audit = NonFiniteAudit(
        n_total_entries=len(all_inputs),
        n_nan=0,
        n_pos_inf=0,
        n_neg_inf=0,
        n_reclassified_to_not_measured=len(conflicts),
        affected_genes={g: 1 for g in conflicts},
    )
    return LoadedSignature(
        source_format="discrete",
        is_quantitative=False,
        genes=all_genes,
        up_genes=tuple(up_dedup),
        down_genes=tuple(down_dedup),
        lfc={},
        stat={},
        padj={},
        not_measured_genes=tuple(conflicts),
        id_mapping_report=report,
        nonfinite_audit=audit,
        warnings=tuple(warnings),
    )


def _collapse_duplicate_cell(
    records: list[tuple[float | None, float | None, float | None]],
    policy: DuplicatePolicy,
    gene: str,
    pert: str,
) -> tuple[float | None, float | None, float | None]:
    """Collapse duplicate ``(lfc, stat, padj)`` rows honoring Tara (never NaN -> 0.0)."""
    if len(records) == 1:
        return records[0]
    if policy == "error":
        raise ValueError(
            f"Duplicate gene {gene!r} in perturbation {pert!r} ({len(records)} rows) "
            "under duplicate_policy='error'"
        )

    measured = [r for r in records if r[0] is not None]
    if not measured:
        return (None, None, None)

    if policy == "first":
        return measured[0]

    if policy == "mean":
        lfc_vals = [r[0] for r in measured if r[0] is not None]
        stat_vals = [r[1] for r in measured if r[1] is not None]
        padj_vals = [r[2] for r in measured if r[2] is not None]
        return (
            float(sum(lfc_vals) / len(lfc_vals)),
            float(sum(stat_vals) / len(stat_vals)) if stat_vals else None,
            float(sum(padj_vals) / len(padj_vals)) if padj_vals else None,
        )

    # policy == "max_abs_stat": largest finite |stat|, tie-break by largest |lfc|,
    # then smallest padj, then earliest row index.
    def _rank_key(item: tuple[int, tuple[float | None, float | None, float | None]]) -> tuple[
        int, float, float, float, int
    ]:
        idx, (lfc_v, stat_v, padj_v) = item
        has_stat = 1 if stat_v is not None else 0
        abs_stat = abs(stat_v) if stat_v is not None else 0.0
        abs_lfc = abs(lfc_v) if lfc_v is not None else 0.0
        neg_padj = -padj_v if padj_v is not None else -1.0
        return (has_stat, abs_stat, abs_lfc, neg_padj, -idx)

    _, best = max(enumerate(measured), key=_rank_key)
    return best


def load_de_table(
    path: str | Path,
    *,
    format: DEFormat | Literal["auto"] = "auto",
    gene_col: str | None = None,
    lfc_col: str | None = None,
    stat_col: str | None = None,
    padj_col: str | None = None,
    perturbation_col: str | None = None,
    normalize_ids: bool = True,
    bridge: IdBridge | None = None,
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    duplicate_policy: DuplicatePolicy = "max_abs_stat",
) -> LoadedDETable:
    """Load a tabular DE file (DESeq2/edgeR/limma/scanpy/cell-eval2/generic) with Tara rules."""
    file_path = Path(path)
    columns, rows = _read_tabular_rows(file_path)
    detected_format: DEFormat = detect_de_format(columns) if format == "auto" else format

    g_col = _find_column(columns, _GENE_COL_CANDIDATES, override=gene_col)
    if g_col is None:
        raise ValueError(
            f"Could not detect gene identifier column in {file_path.name} "
            f"(columns={columns}); pass gene_col explicitly."
        )

    l_col = _find_column(columns, _LFC_COL_CANDIDATES, override=lfc_col)
    if l_col is None:
        raise ValueError(
            f"Could not detect log-fold-change column in {file_path.name} "
            f"(columns={columns}); pass lfc_col explicitly."
        )

    s_col = _find_column(columns, _STAT_COL_CANDIDATES, override=stat_col)
    p_col = _find_column(columns, _PADJ_COL_CANDIDATES, override=padj_col)

    pert_col: str | None = None
    if perturbation_col is not None:
        pert_col = _find_column(columns, _PERT_COL_CANDIDATES, override=perturbation_col)
    elif detected_format in ("cell_eval2", "scanpy"):
        pert_col = _find_column(columns, _PERT_COL_CANDIDATES)

    raw_gene_ids = [
        "" if row.get(g_col) is None else str(row.get(g_col)).strip() for row in rows
    ]
    unique_raw_ids = list(dict.fromkeys(raw_gene_ids))
    warnings: list[str] = []

    if normalize_ids:
        active_bridge = bridge or get_default_id_bridge()
        unique_entries, unique_report = active_bridge.resolve_many(
            unique_raw_ids,
            ambiguity_policy=ambiguity_policy,
        )
        raw_to_canon: dict[str, str | None] = {
            raw_id: entry.hgnc_symbol
            for raw_id, entry in zip(unique_raw_ids, unique_entries, strict=True)
        }
        canonical_per_row: list[str | None] = [raw_to_canon[rid] for rid in raw_gene_ids]
        if unique_report.n_ambiguous > 0:
            warnings.append(
                f"{unique_report.n_ambiguous} ambiguous unique gene ID(s) skipped under "
                f"policy={ambiguity_policy!r}."
            )
        if unique_report.n_unresolved > 0:
            warnings.append(
                f"{unique_report.n_unresolved} unresolved unique gene ID(s) skipped."
            )
    else:
        canonical_per_row = [gid.upper() if gid else None for gid in raw_gene_ids]
        n_ok = sum(1 for gid in unique_raw_ids if gid)
        n_bad = len(unique_raw_ids) - n_ok
        unique_report = IdMappingReport(
            input_namespace="raw",
            n_input=len(unique_raw_ids),
            n_resolved_exact=n_ok,
            n_unresolved=n_bad,
            unresolved_ids=["<blank>"] * n_bad,
            duplicate_genes_collapsed={},
        )

    # Accumulate per (perturbation, canonical_gene) while auditing non-finite LFCs.
    pert_order: list[str] = []
    pert_seen: set[str] = set()
    gene_order: list[str] = []
    gene_seen: set[str] = set()
    cell_buckets: dict[tuple[str, str], list[tuple[float | None, float | None, float | None]]] = {}

    n_total_lfc = 0
    n_nan = 0
    n_pos_inf = 0
    n_neg_inf = 0
    affected_genes: Counter[str] = Counter()

    for row, canon_gene in zip(rows, canonical_per_row, strict=True):
        if canon_gene is None:
            continue
        pert_label = (
            str(row.get(pert_col)).strip()
            if pert_col is not None and row.get(pert_col) is not None
            else "query"
        )
        if not pert_label:
            pert_label = "query"

        if pert_label not in pert_seen:
            pert_seen.add(pert_label)
            pert_order.append(pert_label)
        if canon_gene not in gene_seen:
            gene_seen.add(canon_gene)
            gene_order.append(canon_gene)

        n_total_lfc += 1
        lfc_val, lfc_cat = _parse_float_tara(row.get(l_col))
        if lfc_cat != "finite":
            if lfc_cat == "nan":
                n_nan += 1
            elif lfc_cat == "pos_inf":
                n_pos_inf += 1
            else:
                n_neg_inf += 1
            affected_genes[canon_gene] += 1

        stat_val = _parse_float_tara(row.get(s_col))[0] if s_col is not None else None
        padj_val = _parse_float_tara(row.get(p_col))[0] if p_col is not None else None
        cell_buckets.setdefault((pert_label, canon_gene), []).append(
            (lfc_val, stat_val, padj_val)
        )

    n_p = len(pert_order)
    n_g = len(gene_order)
    lfc_mat = np.full((n_p, n_g), np.nan, dtype=np.float32)
    stat_mat = np.full((n_p, n_g), np.nan, dtype=np.float32) if s_col is not None else None
    padj_mat = np.full((n_p, n_g), np.nan, dtype=np.float32) if p_col is not None else None

    pert_to_idx = {p: i for i, p in enumerate(pert_order)}
    gene_to_idx = {g: j for j, g in enumerate(gene_order)}
    collapsed_counts: Counter[str] = Counter()

    for (pert_label, canon_gene), bucket in cell_buckets.items():
        if len(bucket) > 1:
            collapsed_counts[canon_gene] += len(bucket) - 1
        lfc_v, stat_v, padj_v = _collapse_duplicate_cell(
            bucket, duplicate_policy, canon_gene, pert_label
        )
        pi = pert_to_idx[pert_label]
        gj = gene_to_idx[canon_gene]
        if lfc_v is not None:
            if abs(lfc_v) <= _FLOAT32_MAX:
                lfc_mat[pi, gj] = np.float32(lfc_v)
            else:
                if lfc_v > 0:
                    n_pos_inf += 1
                else:
                    n_neg_inf += 1
                affected_genes[canon_gene] += 1
        if stat_mat is not None and stat_v is not None and abs(stat_v) <= _FLOAT32_MAX:
            stat_mat[pi, gj] = np.float32(stat_v)
        if padj_mat is not None and padj_v is not None and abs(padj_v) <= _FLOAT32_MAX:
            padj_mat[pi, gj] = np.float32(padj_v)

    if collapsed_counts:
        warnings.append(
            f"Collapsed duplicate rows across {len(collapsed_counts)} gene(s) using "
            f"duplicate_policy={duplicate_policy!r}."
        )

    measured_mask = np.isfinite(lfc_mat)
    if (
        l_col.strip().lower() == "fold_change"
        and bool(measured_mask.any())
        and bool(np.all(lfc_mat[measured_mask] >= 0.0))
    ):
        warnings.append(
            "Column 'fold_change' contains exclusively non-negative values; verify "
            "whether values are linear fold-change ratios (centered at 1.0) rather "
            "than log2 fold-changes before scoring."
        )

    id_report = unique_report.model_copy(
        update={
            "duplicate_genes_collapsed": {
                gene: cnt + 1 for gene, cnt in sorted(collapsed_counts.items())
            }
        }
    )
    n_reclassified = n_nan + n_pos_inf + n_neg_inf
    if n_reclassified > 0:
        warnings.append(
            f"Tara audit: {n_reclassified} non-finite LFC entry/entries "
            f"(nan={n_nan}, +inf={n_pos_inf}, -inf={n_neg_inf}) kept as not_measured (NaN)."
        )

    audit = NonFiniteAudit(
        n_total_entries=n_total_lfc,
        n_nan=n_nan,
        n_pos_inf=n_pos_inf,
        n_neg_inf=n_neg_inf,
        n_reclassified_to_not_measured=n_reclassified,
        affected_genes=dict(sorted(affected_genes.items())),
    )

    return LoadedDETable(
        source_format=detected_format,
        perturbation_column=pert_col,
        perturbations=tuple(pert_order),
        genes=tuple(gene_order),
        lfc_matrix=lfc_mat,
        stat_matrix=stat_mat,
        padj_matrix=padj_mat,
        measured_mask=measured_mask,
        id_mapping_report=id_report,
        nonfinite_audit=audit,
        warnings=tuple(warnings),
    )


def load_signature_from_table(
    path: str | Path,
    *,
    perturbation: str | None = None,
    lfc_threshold: float = 0.0,
    padj_threshold: float | None = None,
    format: DEFormat | Literal["auto"] = "auto",
    gene_col: str | None = None,
    lfc_col: str | None = None,
    stat_col: str | None = None,
    padj_col: str | None = None,
    perturbation_col: str | None = None,
    normalize_ids: bool = True,
    bridge: IdBridge | None = None,
    ambiguity_policy: AmbiguityPolicy = "mark_ambiguous",
    duplicate_policy: DuplicatePolicy = "max_abs_stat",
) -> LoadedSignature:
    """Load a single quantitative query signature from a tabular DE file."""
    if lfc_threshold < 0.0:
        raise ValueError("lfc_threshold must be >= 0.0")
    if padj_threshold is not None and not (0.0 <= padj_threshold <= 1.0):
        raise ValueError("padj_threshold must be in [0.0, 1.0]")

    table = load_de_table(
        path,
        format=format,
        gene_col=gene_col,
        lfc_col=lfc_col,
        stat_col=stat_col,
        padj_col=padj_col,
        perturbation_col=perturbation_col,
        normalize_ids=normalize_ids,
        bridge=bridge,
        ambiguity_policy=ambiguity_policy,
        duplicate_policy=duplicate_policy,
    )

    if len(table.perturbations) == 0:
        row_idx: int | None = None
    elif perturbation is not None:
        if perturbation not in table.perturbations:
            raise KeyError(
                f"Perturbation {perturbation!r} not found in {table.perturbations[:10]}"
            )
        row_idx = table.perturbations.index(perturbation)
    elif len(table.perturbations) == 1:
        row_idx = 0
    else:
        raise ValueError(
            f"Table contains {len(table.perturbations)} perturbations "
            f"({table.perturbations[:5]}...); specify perturbation=... explicitly."
        )

    lfc_map: dict[str, float] = {}
    stat_map: dict[str, float] = {}
    padj_map: dict[str, float] = {}
    not_measured: list[str] = []
    up_pairs: list[tuple[float, str]] = []
    down_pairs: list[tuple[float, str]] = []

    if row_idx is not None:
        for gj, gene in enumerate(table.genes):
            if not bool(table.measured_mask[row_idx, gj]):
                not_measured.append(gene)
                continue
            lfc_v = float(table.lfc_matrix[row_idx, gj])
            lfc_map[gene] = lfc_v

            if table.stat_matrix is not None:
                raw_s = float(table.stat_matrix[row_idx, gj])
                if math.isfinite(raw_s):
                    stat_map[gene] = raw_s

            padj_v: float | None = None
            if table.padj_matrix is not None:
                raw_p = float(table.padj_matrix[row_idx, gj])
                if math.isfinite(raw_p):
                    padj_v = raw_p
                    padj_map[gene] = raw_p

            passes_padj = padj_threshold is None or (
                padj_v is not None and padj_v <= padj_threshold
            )
            if passes_padj and lfc_v > lfc_threshold:
                up_pairs.append((lfc_v, gene))
            elif passes_padj and lfc_v < -lfc_threshold:
                down_pairs.append((lfc_v, gene))

    up_pairs.sort(key=lambda item: (-item[0], item[1]))
    down_pairs.sort(key=lambda item: (item[0], item[1]))

    return LoadedSignature(
        source_format=table.source_format,
        is_quantitative=True,
        genes=tuple(lfc_map.keys()),
        up_genes=tuple(g for _, g in up_pairs),
        down_genes=tuple(g for _, g in down_pairs),
        lfc=lfc_map,
        stat=stat_map,
        padj=padj_map,
        not_measured_genes=tuple(not_measured),
        id_mapping_report=table.id_mapping_report,
        nonfinite_audit=table.nonfinite_audit,
        warnings=table.warnings,
    )


__all__ = [
    "detect_de_format",
    "load_de_table",
    "load_discrete_signature",
    "load_signature_from_table",
]
