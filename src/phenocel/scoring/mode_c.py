"""Moderated Mode C target modulation scoring (``s0`` shrinkage, ``delta_min``, Tara basal).

Implements Gate D1 moderated Mode C specificity scoring:
``target_specificity_score(k, T) = target_signal(k, T) / (RMS_off(k, T) + s0)``
with empirical ``s0 = median(RMS_off)``, minimum effect floor ``delta_min = 0.05``,
Stage 1 sign-contradiction guard (when ``stage1_csc`` is available), embedded basal
expression under Tara semantics (``not_measured`` vs measured ``0.0``), and the
mandatory mechanistic guardrail (mRNA knockdown != TKI enzymatic inhibition).

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``, and
sibling modules inside ``phenocel.scoring``.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import (
    MRNA_VS_ENZYMATIC_NOTICE,
    KinaseFamily,
    Modality,
    TargetBasalSummaryV2,
)
from phenocel.scoring.pack_protocols import PackLike

DEFAULT_MODE_C_DELTA_MIN: Final[float] = 0.05
MODE_C_S0_FLOOR: Final[float] = 1e-8
_DEFAULT_MODE_C_MODALITIES: Final[tuple[Modality, ...]] = ("small_molecule",)
Stage1SignGuard = Literal["no_contradiction", "none"]


@dataclass(frozen=True)
class ModeCCatalogResult:
    """Batch Mode C evaluation output aligned ``0..M-1``."""

    targets: tuple[tuple[str, Literal["up", "down"]], ...]
    target_summaries: tuple[TargetBasalSummaryV2, ...]
    s0: float
    delta_min: float
    target_signal: NDArray[np.float64]
    target_specificity: NDArray[np.float64]
    tau: NDArray[np.float64]
    n_targets_measured: NDArray[np.int32]
    eligible_mask: NDArray[np.bool_]
    stage1_contradicted: NDArray[np.bool_]
    n_eligible: int


@dataclass(frozen=True)
class ModeCSingleRowResult:
    """Exact O(1) Mode C evaluation for a single perturbation row ``row_idx``."""

    targets: tuple[tuple[str, Literal["up", "down"]], ...]
    target_summaries: tuple[TargetBasalSummaryV2, ...]
    s0: float
    delta_min: float
    target_signal: float | None
    target_specificity: float | None
    n_targets_measured: int
    eligible: bool
    stage1_contradicted: bool
    matched_genes_up: tuple[str, ...]
    matched_genes_down: tuple[str, ...]
    aggravated_genes_up: tuple[str, ...]
    aggravated_genes_down: tuple[str, ...]


def normalize_target_specs(
    target_genes: Sequence[str] | Mapping[str, Literal["up", "down"]],
    *,
    direction: Literal["up", "down"] = "down",
) -> tuple[tuple[str, Literal["up", "down"]], ...]:
    """Normalize target gene list or ``{gene: direction}`` mapping deterministically."""
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down' (got {direction!r})")
    if isinstance(target_genes, (str, bytes)):
        raise ValueError(
            "target_genes must be a sequence of gene symbols or a {gene: direction} mapping, "
            "not a bare str"
        )

    out: list[tuple[str, Literal["up", "down"]]] = []
    seen: set[str] = set()
    if isinstance(target_genes, Mapping):
        for raw_g, raw_dir in target_genes.items():
            if not isinstance(raw_g, str) or not raw_g.strip():
                raise ValueError(f"Target gene symbol must be non-blank (got {raw_g!r})")
            if raw_dir not in ("up", "down"):
                raise ValueError(
                    f"Target direction for {raw_g!r} must be 'up' or 'down' (got {raw_dir!r})"
                )
            sym = raw_g.strip().upper()
            if sym not in seen:
                seen.add(sym)
                out.append((sym, raw_dir))
    else:
        for raw_g in target_genes:
            if not isinstance(raw_g, str) or not raw_g.strip():
                raise ValueError(f"Target gene symbol must be non-blank (got {raw_g!r})")
            sym = raw_g.strip().upper()
            if sym not in seen:
                seen.add(sym)
                out.append((sym, direction))

    if not out:
        raise ValueError("At least one target gene is required for Mode C scoring")
    return tuple(out)


def compute_empirical_s0(pack: PackLike, *, n_targets: int) -> float:
    """Compute empirical shrinkage stabilizer ``s0 = median(RMS_off)`` in O(1) over metadata."""
    l2 = np.asarray(pack.metadata.l2_offtarget_norm, dtype=np.float64)
    n_meas = np.asarray(pack.metadata.n_genes_measured, dtype=np.float64)
    valid = np.isfinite(l2) & (l2 >= 0.0) & (n_meas > float(max(1, n_targets)))
    if not bool(np.any(valid)):
        return MODE_C_S0_FLOOR
    rms_all = l2[valid] / np.sqrt(n_meas[valid])
    med = float(np.median(rms_all))
    if not math.isfinite(med) or med < MODE_C_S0_FLOOR:
        return MODE_C_S0_FLOOR
    return med


def _upper_gene_to_col(pack: PackLike) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for sym, idx in pack.gene_metadata.gene_to_col.items():
        key = str(sym).strip().upper()
        if key and key not in lookup:
            lookup[key] = int(idx)
    if len(lookup) < pack.n_genes:
        for idx, sym in enumerate(pack.gene_metadata.hgnc_symbol):
            key = str(sym).strip().upper()
            if key and key not in lookup:
                lookup[key] = idx
    return lookup


def _build_target_basal_summary(
    pack: PackLike,
    gene_sym: str,
    desired_dir: Literal["up", "down"],
    col_idx: int | None,
    *,
    delta_min: float,
    row_mask: NDArray[np.bool_] | None = None,
    col_vals: NDArray[np.float32] | None = None,
) -> TargetBasalSummaryV2:
    basal_status, basal_mean, basal_frac = pack.gene_basal(gene_sym)
    if col_idx is None:
        return TargetBasalSummaryV2(
            gene=gene_sym,
            uniprot_id=None,
            kinase_family="non_kinase",
            desired_direction=desired_dir,
            basal_status="not_measured",
            basal_mean_expr=None,
            basal_expressed_frac=None,
            n_catalog_measured=0,
            lfc_min=None,
            lfc_max=None,
            low_dynamic_range_alert=True,
            mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
        )

    u_ids = pack.gene_metadata.uniprot_ids[col_idx]
    uniprot_id = str(u_ids[0]).strip() if len(u_ids) > 0 and str(u_ids[0]).strip() else None
    kinase_family: KinaseFamily = pack.gene_metadata.kinase_family[col_idx]

    if col_vals is None:
        vals_arr, _ = pack.gene_de_column(gene_sym)
    else:
        vals_arr = col_vals

    sub = vals_arr[row_mask] if row_mask is not None else vals_arr
    fin = sub[np.isfinite(sub)]
    n_cat_meas = int(fin.size)
    if n_cat_meas == 0:
        return TargetBasalSummaryV2(
            gene=gene_sym,
            uniprot_id=uniprot_id,
            kinase_family=kinase_family,
            desired_direction=desired_dir,
            basal_status=basal_status,
            basal_mean_expr=basal_mean,
            basal_expressed_frac=basal_frac,
            n_catalog_measured=0,
            lfc_min=None,
            lfc_max=None,
            low_dynamic_range_alert=True,
            mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
        )

    lfc_min = float(np.min(fin))
    lfc_max = float(np.max(fin))
    max_aligned = lfc_max if desired_dir == "up" else -lfc_min
    low_dr = bool(max_aligned < float(delta_min))

    return TargetBasalSummaryV2(
        gene=gene_sym,
        uniprot_id=uniprot_id,
        kinase_family=kinase_family,
        desired_direction=desired_dir,
        basal_status=basal_status,
        basal_mean_expr=basal_mean,
        basal_expressed_frac=basal_frac,
        n_catalog_measured=n_cat_meas,
        lfc_min=lfc_min,
        lfc_max=lfc_max,
        low_dynamic_range_alert=low_dr,
        mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
    )


def _mono_modality_specificity_tau(
    specificity: NDArray[np.float64],
    row_modalities: Sequence[Modality],
    eval_mask: NDArray[np.bool_],
) -> NDArray[np.float64]:
    m = int(specificity.size)
    tau = np.full(m, np.nan, dtype=np.float64)
    groups: dict[str, list[int]] = {}
    for i in range(m):
        if bool(eval_mask[i]) and math.isfinite(float(specificity[i])):
            groups.setdefault(str(row_modalities[i]), []).append(i)

    for indices in groups.values():
        k_g = len(indices)
        idx_arr = np.asarray(indices, dtype=np.int64)
        vals = specificity[idx_arr]
        if k_g <= 1:
            tau[idx_arr] = np.where(vals > 0.0, 100.0, np.where(vals < 0.0, -100.0, 0.0))
            continue
        abs_vals = np.abs(vals)
        sorted_abs = np.sort(abs_vals)
        strictly_less = np.searchsorted(sorted_abs, abs_vals, side="left").astype(np.float64)
        signs = np.where(vals > 0.0, 1.0, np.where(vals < 0.0, -1.0, 0.0))
        g_tau = np.clip(signs * (100.0 / float(k_g - 1)) * strictly_less, -100.0, 100.0)
        g_tau[vals == 0.0] = 0.0
        tau[idx_arr] = g_tau
    return tau


def score_mode_c_catalog(
    pack: PackLike,
    target_genes: Sequence[str] | Mapping[str, Literal["up", "down"]],
    *,
    direction: Literal["up", "down"] = "down",
    delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
    stage1_sign_guard: Stage1SignGuard = "no_contradiction",
    modalities: Collection[Modality] | None = _DEFAULT_MODE_C_MODALITIES,
) -> ModeCCatalogResult:
    """Compute Gate D1 moderated Mode C target modulation scores across ``pack``."""
    if isinstance(delta_min, bool) or not math.isfinite(float(delta_min)) or float(delta_min) < 0.0:
        raise ValueError(f"delta_min must be a finite float >= 0.0 (got {delta_min!r})")
    if stage1_sign_guard not in ("no_contradiction", "none"):
        raise ValueError(
            f"stage1_sign_guard must be 'no_contradiction' or 'none' (got {stage1_sign_guard!r})"
        )

    targets = normalize_target_specs(target_genes, direction=direction)
    m = pack.n_perturbations
    sym_to_col = _upper_gene_to_col(pack)

    if modalities is not None:
        allowed_mods = frozenset(modalities)
        mod_mask = np.asarray(
            [mod in allowed_mods for mod in pack.metadata.modality],
            dtype=np.bool_,
        )
    else:
        mod_mask = np.ones(m, dtype=np.bool_)

    present_cols: list[int] = []
    present_signs: list[float] = []
    col_arrays: list[NDArray[np.float32]] = []
    summaries: list[TargetBasalSummaryV2] = []

    for sym, desired_dir in targets:
        col_idx = sym_to_col.get(sym)
        if col_idx is not None:
            col_vals, _ = pack.gene_de_column(sym)
            present_cols.append(col_idx)
            present_signs.append(1.0 if desired_dir == "up" else -1.0)
            col_arrays.append(col_vals)
            summaries.append(
                _build_target_basal_summary(
                    pack,
                    sym,
                    desired_dir,
                    col_idx,
                    delta_min=float(delta_min),
                    row_mask=mod_mask,
                    col_vals=col_vals,
                )
            )
        else:
            summaries.append(
                _build_target_basal_summary(
                    pack,
                    sym,
                    desired_dir,
                    None,
                    delta_min=float(delta_min),
                    row_mask=mod_mask,
                )
            )

    s0 = compute_empirical_s0(pack, n_targets=len(present_cols))
    target_signal = np.full(m, np.nan, dtype=np.float64)
    target_spec = np.full(m, np.nan, dtype=np.float64)
    n_t_meas = np.zeros(m, dtype=np.int32)
    stage1_contradicted = np.zeros(m, dtype=np.bool_)
    eligible_mask = np.zeros(m, dtype=np.bool_)

    if present_cols and m > 0:
        t_mat = np.column_stack([arr.astype(np.float64) for arr in col_arrays])  # (M, T_present)
        signs_arr = np.asarray(present_signs, dtype=np.float64)
        valid_t = np.isfinite(t_mat)
        n_t_meas = np.sum(valid_t, axis=1, dtype=np.int32)

        t_zero = np.where(valid_t, t_mat, 0.0)
        signed_sum = t_zero @ signs_arr
        target_sq = np.einsum("ij,ij->i", t_zero, t_zero)

        l2_norm = np.asarray(pack.metadata.l2_offtarget_norm, dtype=np.float64)
        n_genes_meas = np.asarray(pack.metadata.n_genes_measured, dtype=np.int32)
        n_off = n_genes_meas - n_t_meas

        valid_row = (n_t_meas > 0) & (n_off >= 1) & np.isfinite(l2_norm) & (l2_norm >= 0.0)
        if bool(np.any(valid_row)):
            vr = valid_row
            sig = signed_sum[vr] / n_t_meas[vr].astype(np.float64)
            off_sq = np.maximum(0.0, l2_norm[vr] * l2_norm[vr] - target_sq[vr])
            rms_off = np.sqrt(off_sq / n_off[vr].astype(np.float64))
            spec = sig / (rms_off + s0)
            target_signal[vr] = sig
            target_spec[vr] = spec

        if stage1_sign_guard == "no_contradiction" and pack.stage1_csc is not None:
            s1_csc = pack.stage1_csc
            for col_idx, sigma in zip(present_cols, present_signs, strict=True):
                start = int(s1_csc.indptr[col_idx])
                end = int(s1_csc.indptr[col_idx + 1])
                if end > start:
                    rows_col = s1_csc.indices[start:end]
                    vals_col = s1_csc.data[start:end]
                    bad_pos = (sigma * vals_col) < 0.0
                    if bool(np.any(bad_pos)):
                        stage1_contradicted[rows_col[bad_pos]] = True

        eligible_mask = (
            mod_mask
            & np.isfinite(target_signal)
            & np.isfinite(target_spec)
            & (target_signal >= float(delta_min))
            & (~stage1_contradicted)
        )

    tau = _mono_modality_specificity_tau(target_spec, pack.metadata.modality, mod_mask)
    return ModeCCatalogResult(
        targets=targets,
        target_summaries=tuple(summaries),
        s0=s0,
        delta_min=float(delta_min),
        target_signal=target_signal,
        target_specificity=target_spec,
        tau=tau,
        n_targets_measured=n_t_meas,
        eligible_mask=eligible_mask,
        stage1_contradicted=stage1_contradicted,
        n_eligible=int(np.sum(eligible_mask)),
    )


def score_mode_c_single_row(
    pack: PackLike,
    row_idx: int,
    target_genes: Sequence[str] | Mapping[str, Literal["up", "down"]],
    *,
    direction: Literal["up", "down"] = "down",
    delta_min: float = DEFAULT_MODE_C_DELTA_MIN,
    stage1_sign_guard: Stage1SignGuard = "no_contradiction",
) -> ModeCSingleRowResult:
    """Exact O(1) moderated Mode C evaluation for a single perturbation row ``row_idx``."""
    if isinstance(delta_min, bool) or not math.isfinite(float(delta_min)) or float(delta_min) < 0.0:
        raise ValueError(f"delta_min must be a finite float >= 0.0 (got {delta_min!r})")
    if stage1_sign_guard not in ("no_contradiction", "none"):
        raise ValueError(
            f"stage1_sign_guard must be 'no_contradiction' or 'none' (got {stage1_sign_guard!r})"
        )

    targets = normalize_target_specs(target_genes, direction=direction)
    sym_to_col = _upper_gene_to_col(pack)
    row_vals, _ = pack.gene_de_row(row_idx)

    present_cols: list[int] = []
    present_signs: list[float] = []
    present_syms: list[str] = []
    summaries: list[TargetBasalSummaryV2] = []

    for sym, desired_dir in targets:
        col_idx = sym_to_col.get(sym)
        if col_idx is not None:
            present_cols.append(col_idx)
            present_signs.append(1.0 if desired_dir == "up" else -1.0)
            present_syms.append(sym)
        # O(1) basal summary using single-row / catalog metadata; note lfc_min/max over row if O(1)
        basal_status, basal_mean, basal_frac = pack.gene_basal(sym)
        if col_idx is None:
            summaries.append(
                TargetBasalSummaryV2(
                    gene=sym,
                    uniprot_id=None,
                    kinase_family="non_kinase",
                    desired_direction=desired_dir,
                    basal_status="not_measured",
                    basal_mean_expr=None,
                    basal_expressed_frac=None,
                    n_catalog_measured=0,
                    lfc_min=None,
                    lfc_max=None,
                    low_dynamic_range_alert=True,
                    mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
                )
            )
        else:
            u_ids = pack.gene_metadata.uniprot_ids[col_idx]
            uniprot_id = (
                str(u_ids[0]).strip() if len(u_ids) > 0 and str(u_ids[0]).strip() else None
            )
            kinase_family: KinaseFamily = pack.gene_metadata.kinase_family[col_idx]
            rv = float(row_vals[col_idx])
            if math.isfinite(rv):
                # O(1) single-row mode inspects only one candidate, not the full catalog;
                # never conflate a single candidate's LFC with catalog-wide dynamic range.
                summaries.append(
                    TargetBasalSummaryV2(
                        gene=sym,
                        uniprot_id=uniprot_id,
                        kinase_family=kinase_family,
                        desired_direction=desired_dir,
                        basal_status=basal_status,
                        basal_mean_expr=basal_mean,
                        basal_expressed_frac=basal_frac,
                        n_catalog_measured=1,
                        lfc_min=rv,
                        lfc_max=rv,
                        low_dynamic_range_alert=False,
                        mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
                    )
                )
            else:
                summaries.append(
                    TargetBasalSummaryV2(
                        gene=sym,
                        uniprot_id=uniprot_id,
                        kinase_family=kinase_family,
                        desired_direction=desired_dir,
                        basal_status=basal_status,
                        basal_mean_expr=basal_mean,
                        basal_expressed_frac=basal_frac,
                        n_catalog_measured=0,
                        lfc_min=None,
                        lfc_max=None,
                        low_dynamic_range_alert=False,
                        mrna_vs_enzymatic_notice=MRNA_VS_ENZYMATIC_NOTICE,
                    )
                )

    s0 = compute_empirical_s0(pack, n_targets=len(present_cols))
    matched_up: list[str] = []
    matched_down: list[str] = []
    agg_up: list[str] = []
    agg_down: list[str] = []

    signed_sum = 0.0
    target_sq = 0.0
    n_t_meas = 0

    for col_idx, sigma, sym in zip(present_cols, present_signs, present_syms, strict=True):
        val = float(row_vals[col_idx])
        if not math.isfinite(val):
            continue
        n_t_meas += 1
        signed_sum += sigma * val
        target_sq += val * val
        if sigma * val > 0.0:
            if sigma > 0.0:
                matched_up.append(sym)
            else:
                matched_down.append(sym)
        elif sigma * val < 0.0:
            if sigma > 0.0:
                agg_up.append(sym)
            else:
                agg_down.append(sym)

    l2 = float(pack.metadata.l2_offtarget_norm[row_idx])
    n_genes_meas = int(pack.metadata.n_genes_measured[row_idx])
    n_off = n_genes_meas - n_t_meas

    stage1_contra = False
    if stage1_sign_guard == "no_contradiction" and pack.stage1_csc is not None and present_cols:
        s1_cols, s1_vals = pack.stage1_row(row_idx)
        s1_map = {int(c): float(v) for c, v in zip(s1_cols.tolist(), s1_vals.tolist(), strict=True)}
        for col_idx, sigma in zip(present_cols, present_signs, strict=True):
            s1_v = s1_map.get(col_idx)
            if s1_v is not None and (sigma * s1_v) < 0.0:
                stage1_contra = True
                break

    if n_t_meas == 0 or n_off < 1 or not math.isfinite(l2) or l2 < 0.0:
        return ModeCSingleRowResult(
            targets=targets,
            target_summaries=tuple(summaries),
            s0=s0,
            delta_min=float(delta_min),
            target_signal=None,
            target_specificity=None,
            n_targets_measured=n_t_meas,
            eligible=False,
            stage1_contradicted=stage1_contra,
            matched_genes_up=tuple(matched_up),
            matched_genes_down=tuple(matched_down),
            aggravated_genes_up=tuple(agg_up),
            aggravated_genes_down=tuple(agg_down),
        )

    t_signal = signed_sum / float(n_t_meas)
    off_sq = max(0.0, l2 * l2 - target_sq)
    rms_off = math.sqrt(off_sq / float(n_off))
    t_spec = t_signal / (rms_off + s0)
    eligible = bool((t_signal >= float(delta_min)) and (not stage1_contra))

    return ModeCSingleRowResult(
        targets=targets,
        target_summaries=tuple(summaries),
        s0=s0,
        delta_min=float(delta_min),
        target_signal=float(t_signal),
        target_specificity=float(t_spec),
        n_targets_measured=n_t_meas,
        eligible=eligible,
        stage1_contradicted=stage1_contra,
        matched_genes_up=tuple(matched_up),
        matched_genes_down=tuple(matched_down),
        aggravated_genes_up=tuple(agg_up),
        aggravated_genes_down=tuple(agg_down),
    )


__all__ = [
    "DEFAULT_MODE_C_DELTA_MIN",
    "MODE_C_S0_FLOOR",
    "ModeCCatalogResult",
    "ModeCSingleRowResult",
    "Stage1SignGuard",
    "compute_empirical_s0",
    "normalize_target_specs",
    "score_mode_c_catalog",
    "score_mode_c_single_row",
]
