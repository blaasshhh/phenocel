"""Experimental viability assessment and decoupled Szalai stress/proliferation hook.

Implements:
- Concrete ``PackBuilder`` hook ``make_szalai_hook()`` producing decoupled
  ``acute_stress_z`` and ``prolif_arrest_z`` standardized strictly over
  ``modality == "small_molecule"`` reference rows.
- Indication-aware ``assess_row_viability()`` honoring Tara ``not_measured != 0.0``,
  Ajuste #4 (always attaching finite Szalai axes alongside measured experimental
  viability, and scoring driver-selective compounds as ``severity="none"`` in
  oncology/unspecified vs ``severity="moderate"`` in non-oncology), and Decision #2
  (``resolve_exclude_pan_cytotoxic``).

DAG invariant: imports ONLY Python stdlib, ``numpy``, ``phenocel.schemas``, and
``phenocel.scoring.pack_protocols``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import (
    IndicationContext,
    Modality,
    ViabilityAssessment,
    ViabilitySeverity,
)
from phenocel.scoring.pack_protocols import PackLike

SZALAI_STRESS_UP: Final[tuple[str, ...]] = (
    "DDIT3",
    "ATF3",
    "ATF4",
    "CDKN1A",
    "GADD45A",
    "HSPA1A",
)
SZALAI_PROLIF_DOWN: Final[tuple[str, ...]] = (
    "MKI67",
    "TOP2A",
    "CDK1",
    "BIRC5",
)
SZALAI_STRESS_MODERATE_Z: Final[float] = 2.0
SZALAI_STRESS_HIGH_Z: Final[float] = 3.0

EMERALDBAY_PAN_TOX_THRESHOLD: Final[float] = 1.0
EMERALDBAY_DRIVER_SEL_THRESHOLD: Final[float] = 0.40
PRISM_PAN_TOX_THRESHOLD: Final[float] = 1.5
PRISM_DRIVER_SEL_THRESHOLD: Final[float] = 1.0

_SCALE_EPS: Final[float] = 1e-12
_MIN_SMALL_MOLECULE_REF: Final[int] = 5


@dataclass(frozen=True)
class SzalaiComputationResult:
    """Output returned by ``make_szalai_hook`` (matches ``SzalaiHookResultLike``)."""

    acute_stress_z: NDArray[np.float32]
    prolif_arrest_z: NDArray[np.float32]
    szalai_panel: dict[str, Any] = field(default_factory=dict)


def make_szalai_hook() -> Callable[
    [NDArray[np.float32], tuple[str, ...], tuple[Modality, ...]],
    SzalaiComputationResult,
]:
    """Return a concrete ``SzalaiHook`` computing decoupled stress/proliferation Z-scores.

    - ``acute_stress_z``: mean of ``SZALAI_STRESS_UP`` (requires ``>= 2`` finite genes).
    - ``prolif_arrest_z``: ``-mean`` of ``SZALAI_PROLIF_DOWN`` (requires ``>= 2`` finite genes).
    - Standardized (``ddof=1``) strictly over ``modality == "small_molecule"`` rows
      (``>= 5`` finite), then projected onto ``small_molecule`` and ``combinatorial`` rows.
    - Packs with ``< 5`` ``small_molecule`` rows (e.g., Replogle CRISPRi) return all-``NaN``
      with ``szalai_panel["status"] = "not_applicable_no_small_molecules"``.
    """

    def _hook(
        gene_de: NDArray[np.float32],
        genes: tuple[str, ...],
        modalities: tuple[Modality, ...],
    ) -> SzalaiComputationResult:
        m, g = gene_de.shape
        if len(genes) != g:
            raise ValueError(f"genes length ({len(genes)}) != gene_de columns ({g})")
        if len(modalities) != m:
            raise ValueError(f"modalities length ({len(modalities)}) != gene_de rows ({m})")

        gene_to_col: dict[str, int] = {}
        for idx, sym in enumerate(genes):
            key = str(sym).strip().upper()
            if key and key not in gene_to_col:
                gene_to_col[key] = idx

        stress_present = [sym for sym in SZALAI_STRESS_UP if sym in gene_to_col]
        prolif_present = [sym for sym in SZALAI_PROLIF_DOWN if sym in gene_to_col]
        stress_cols = [gene_to_col[sym] for sym in stress_present]
        prolif_cols = [gene_to_col[sym] for sym in prolif_present]

        sm_mask = np.asarray([mod == "small_molecule" for mod in modalities], dtype=np.bool_)
        proj_mask = np.asarray(
            [mod in ("small_molecule", "combinatorial") for mod in modalities],
            dtype=np.bool_,
        )
        n_sm = int(np.sum(sm_mask))

        nan_out = np.full(m, np.nan, dtype=np.float32)
        if n_sm < _MIN_SMALL_MOLECULE_REF:
            return SzalaiComputationResult(
                acute_stress_z=nan_out,
                prolif_arrest_z=nan_out.copy(),
                szalai_panel={
                    "status": "not_applicable_no_small_molecules",
                    "n_small_molecule_rows": n_sm,
                    "stress_genes_present": stress_present,
                    "prolif_genes_present": prolif_present,
                },
            )

        raw_stress = np.full(m, np.nan, dtype=np.float64)
        if len(stress_cols) >= 2:
            sub_s = np.asarray(gene_de[:, stress_cols], dtype=np.float64)
            fin_s = np.isfinite(sub_s)
            cnt_s = np.sum(fin_s, axis=1)
            sum_s = np.sum(np.where(fin_s, sub_s, 0.0), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_stress = np.where(cnt_s >= 2, sum_s / np.maximum(1, cnt_s), np.nan)

        raw_prolif = np.full(m, np.nan, dtype=np.float64)
        if len(prolif_cols) >= 2:
            sub_p = np.asarray(gene_de[:, prolif_cols], dtype=np.float64)
            fin_p = np.isfinite(sub_p)
            cnt_p = np.sum(fin_p, axis=1)
            sum_p = np.sum(np.where(fin_p, sub_p, 0.0), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                raw_prolif = np.where(cnt_p >= 2, -(sum_p / np.maximum(1, cnt_p)), np.nan)

        def _standardize_from_sm(
            raw_axis: NDArray[np.float64],
        ) -> tuple[NDArray[np.float32], float | None, float | None, int]:
            out_z = np.full(m, np.nan, dtype=np.float64)
            ref_mask = sm_mask & np.isfinite(raw_axis)
            n_ref = int(np.sum(ref_mask))
            if n_ref < _MIN_SMALL_MOLECULE_REF:
                return out_z.astype(np.float32), None, None, n_ref
            ref_vals = raw_axis[ref_mask]
            mu = float(np.mean(ref_vals))
            sd = float(np.std(ref_vals, ddof=1))
            apply_mask = proj_mask & np.isfinite(raw_axis)
            if sd > _SCALE_EPS:
                out_z[apply_mask] = (raw_axis[apply_mask] - mu) / sd
            else:
                out_z[apply_mask] = 0.0
            return out_z.astype(np.float32), mu, sd, n_ref

        acute_z, acute_mu, acute_sd, n_ref_acute = _standardize_from_sm(raw_stress)
        prolif_z, prolif_mu, prolif_sd, n_ref_prolif = _standardize_from_sm(raw_prolif)

        computed_any = (acute_mu is not None) or (prolif_mu is not None)
        panel: dict[str, Any] = {
            "status": "computed" if computed_any else "insufficient_gene_coverage",
            "reference_modality": "small_molecule",
            "projected_modalities": ["small_molecule", "combinatorial"],
            "n_small_molecule_rows": n_sm,
            "stress_genes_present": stress_present,
            "prolif_genes_present": prolif_present,
            "n_ref_acute": n_ref_acute,
            "n_ref_prolif": n_ref_prolif,
            "acute_ref_mean": acute_mu,
            "acute_ref_std": acute_sd,
            "prolif_ref_mean": prolif_mu,
            "prolif_ref_std": prolif_sd,
        }
        return SzalaiComputationResult(
            acute_stress_z=acute_z,
            prolif_arrest_z=prolif_z,
            szalai_panel=panel,
        )

    return _hook


def resolve_exclude_pan_cytotoxic(
    indication_context: IndicationContext,
    exclude_pan_cytotoxic: bool | None,
) -> bool:
    """Resolve pan-cytotoxic exclusion policy under Decision #2.

    - Explicit ``True`` / ``False`` is always respected.
    - When ``None``: defaults to ``True`` ONLY in ``indication_context == "non_oncology"``,
      and ``False`` in ``"oncology"`` and ``"unspecified"`` (never silently dropping
      cytotoxic anti-neoplastics in oncology).
    """
    if exclude_pan_cytotoxic is not None:
        return bool(exclude_pan_cytotoxic)
    return indication_context == "non_oncology"


def assess_row_viability(
    pack: PackLike,
    row_idx: int,
    *,
    indication_context: IndicationContext = "unspecified",
) -> tuple[ViabilityAssessment, bool]:
    """Assess viability & cytotoxicity for ``row_idx`` -> ``(assessment, is_pan_cytotoxic)``.

    Honors Tara ``not_measured != 0.0`` and Ajuste #4:
    - Always attaches finite ``szalai_acute_stress_z`` and ``szalai_prolif_arrest_z``
      when present in ``pack.metadata``, even when experimental viability is measured.
    - Separates pan-cytotoxic compounds (``severity="high"``, ``is_pan_cytotoxic=True``)
      from driver-selective compounds (``severity="none"`` in oncology/unspecified vs
      ``severity="moderate"`` in non-oncology; ``is_pan_cytotoxic=False``).
    - Transparently falls back to Szalai ``acute_stress_z`` when experimental viability
      is ``not_measured``.
    """
    if indication_context not in ("oncology", "non_oncology", "unspecified"):
        raise ValueError(f"Unsupported indication_context {indication_context!r}")

    v_status, v_source, v_score, v_sel = pack.viability_for_row(row_idx)

    raw_acute = float(pack.metadata.szalai_acute_stress_z[row_idx])
    raw_prolif = float(pack.metadata.szalai_prolif_arrest_z[row_idx])
    acute_z: float | None = raw_acute if math.isfinite(raw_acute) else None
    prolif_z: float | None = raw_prolif if math.isfinite(raw_prolif) else None

    severity: ViabilitySeverity
    is_pan_cytotoxic = False
    advisory_note: str

    if v_status == "measured" and v_source is not None and v_score is not None:
        if v_source == "emeraldbay_5d":
            pan_thresh = EMERALDBAY_PAN_TOX_THRESHOLD
            sel_thresh = EMERALDBAY_DRIVER_SEL_THRESHOLD
        else:
            pan_thresh = PRISM_PAN_TOX_THRESHOLD
            sel_thresh = PRISM_DRIVER_SEL_THRESHOLD

        is_pan = v_score >= pan_thresh
        is_driver = (not is_pan) and (v_sel is not None and v_sel >= sel_thresh)

        if is_pan:
            severity = "high"
            is_pan_cytotoxic = True
            advisory_note = (
                f"Pan-cytotoxic experimental viability loss in {v_source} "
                f"(viability_score={v_score:.2f} >= {pan_thresh:.2f}; "
                f"indication_context={indication_context})."
            )
        elif is_driver:
            is_pan_cytotoxic = False
            if indication_context == "non_oncology":
                severity = "moderate"
                advisory_note = (
                    f"Driver-selective experimental viability loss in {v_source} "
                    f"(viability_score={v_score:.2f}, selectivity_index={v_sel:.2f} >= "
                    f"{sel_thresh:.2f}); flagged moderate under non_oncology context for "
                    "therapeutic-window counter-screening."
                )
            else:
                severity = "none"
                advisory_note = (
                    f"Driver-selective experimental viability profile in {v_source} "
                    f"(viability_score={v_score:.2f}, selectivity_index={v_sel:.2f} >= "
                    f"{sel_thresh:.2f}); not pan-cytotoxic (preserved under {indication_context})."
                )
        else:
            severity = "none"
            is_pan_cytotoxic = False
            advisory_note = (
                f"Experimental viability measured in {v_source} "
                f"(viability_score={v_score:.2f}); no pan-cytotoxic signal detected."
            )

        return (
            ViabilityAssessment(
                viability_status="measured",
                experimental_source=v_source,
                viability_score=float(v_score),
                selectivity_index=float(v_sel) if v_sel is not None else None,
                szalai_acute_stress_z=acute_z,
                szalai_prolif_arrest_z=prolif_z,
                severity=severity,
                indication_context=indication_context,
                advisory_note=advisory_note,
            ),
            is_pan_cytotoxic,
        )

    # Tara fallback: experimental viability is not_measured -> Szalai acute_stress_z proxy.
    if acute_z is None:
        severity = "not_measured"
        is_pan_cytotoxic = False
        advisory_note = (
            "Experimental viability is not_measured and Szalai acute stress proxy is "
            "not_measured for this perturbation."
        )
    elif acute_z > SZALAI_STRESS_HIGH_Z:
        severity = "high"
        is_pan_cytotoxic = True
        advisory_note = (
            f"Experimental viability is not_measured; Szalai transcriptional fallback "
            f"flags high acute stress (acute_stress_z={acute_z:.2f} > {SZALAI_STRESS_HIGH_Z:.1f}; "
            f"indication_context={indication_context})."
        )
    elif acute_z > SZALAI_STRESS_MODERATE_Z:
        severity = "moderate"
        is_pan_cytotoxic = False
        extra = (
            " Reinforced non-oncology toxicity caution applies."
            if indication_context == "non_oncology"
            else ""
        )
        advisory_note = (
            f"Experimental viability is not_measured; Szalai transcriptional fallback "
            f"flags moderate acute stress (acute_stress_z={acute_z:.2f} in "
            f"({SZALAI_STRESS_MODERATE_Z:.1f}, {SZALAI_STRESS_HIGH_Z:.1f}]).{extra}"
        )
    else:
        severity = "none"
        is_pan_cytotoxic = False
        advisory_note = (
            "Experimental viability is not_measured; Szalai acute stress fallback is "
            f"within normal bounds (acute_stress_z={acute_z:.2f} <= "
            f"{SZALAI_STRESS_MODERATE_Z:.1f})."
        )

    return (
        ViabilityAssessment(
            viability_status="not_measured",
            experimental_source=None,
            viability_score=None,
            selectivity_index=None,
            szalai_acute_stress_z=acute_z,
            szalai_prolif_arrest_z=prolif_z,
            severity=severity,
            indication_context=indication_context,
            advisory_note=advisory_note,
        ),
        is_pan_cytotoxic,
    )


__all__ = [
    "EMERALDBAY_DRIVER_SEL_THRESHOLD",
    "EMERALDBAY_PAN_TOX_THRESHOLD",
    "PRISM_DRIVER_SEL_THRESHOLD",
    "PRISM_PAN_TOX_THRESHOLD",
    "SZALAI_PROLIF_DOWN",
    "SZALAI_STRESS_HIGH_Z",
    "SZALAI_STRESS_MODERATE_Z",
    "SZALAI_STRESS_UP",
    "SzalaiComputationResult",
    "assess_row_viability",
    "make_szalai_hook",
    "resolve_exclude_pan_cytotoxic",
]
