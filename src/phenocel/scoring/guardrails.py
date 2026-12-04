"""Biological guardrails: Szalai viability/stress alerts, promiscuity, and target specificity.

Never silently drops confounded compounds; exposes structured ``ToxicityAlert``
objects, promiscuity flags, and off-target L2-normalized target specificity scores.

DAG invariant: imports ONLY Python stdlib, ``numpy``, and ``phenocel.schemas``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from phenocel.schemas import ToxicityAlert, ToxicitySeverity

STRESS_ALERT_Z: Final[float] = 2.0  # Empirically calibrated in S3B (benchmarks/results_v0.1.json).
STRESS_HIGH_Z: Final[float] = 3.0  # Empirically calibrated in S3B (benchmarks/results_v0.1.json).
PROMISCUITY_ALERT_THRESHOLD: Final[float] = (
    0.15  # Empirically calibrated in S3B (benchmarks/results_v0.1.json).
)
TARGET_SPECIFICITY_EPS: Final[float] = 1e-8


def build_toxicity_alert(
    viability_stress_score: float,
    stress_genes_triggered: Sequence[str] = (),
) -> ToxicityAlert:
    """Build a structured Szalai cytotoxicity/stress ``ToxicityAlert``.

    Thresholds:
    - ``<= 2.0``: ``severity="none"``, ``is_pan_toxic_confounder=False``
    - ``(2.0, 3.0]``: ``severity="moderate"``, ``is_pan_toxic_confounder=True``
    - ``> 3.0``: ``severity="high"``, ``is_pan_toxic_confounder=True``
    """
    score = float(viability_stress_score)
    if not math.isfinite(score):
        raise ValueError(
            f"viability_stress_score must be finite (got {viability_stress_score!r})"
        )

    triggered = [str(gene).strip() for gene in stress_genes_triggered if str(gene).strip()]
    marker_clause = (
        f" Triggered Szalai markers: {', '.join(triggered)}." if triggered else ""
    )

    severity: ToxicitySeverity
    if score <= STRESS_ALERT_Z:
        severity = "none"
        is_pan_toxic = False
        advisory_note = (
            f"No elevated viability/stress confounder detected "
            f"(viability_stress_score={score:.2f} <= {STRESS_ALERT_Z:.1f})."
        )
    elif score <= STRESS_HIGH_Z:
        severity = "moderate"
        is_pan_toxic = True
        advisory_note = (
            f"Moderate cellular stress/viability confounder alert "
            f"(viability_stress_score={score:.2f} in ({STRESS_ALERT_Z:.1f}, "
            f"{STRESS_HIGH_Z:.1f}]): connectivity may partially reflect nonspecific "
            f"stress or cell-cycle arrest; verify dose-response selectivity.{marker_clause}"
        )
    else:
        severity = "high"
        is_pan_toxic = True
        advisory_note = (
            f"High pan-toxic cytotoxicity confounder alert "
            f"(viability_stress_score={score:.2f} > {STRESS_HIGH_Z:.1f}): strong "
            f"apoptosis/ISR induction and proliferation arrest likely drive nonspecific "
            f"connectivity; experimental viability counter-screening is required.{marker_clause}"
        )

    return ToxicityAlert(
        viability_stress_score=score,
        severity=severity,
        is_pan_toxic_confounder=is_pan_toxic,
        stress_genes_triggered=triggered,
        advisory_note=advisory_note,
    )


def promiscuity_alert(score: float) -> bool:
    """Return True when ``promiscuity_score >= 0.15`` (3x the 0.05 catalog baseline)."""
    val = float(score)
    if not math.isfinite(val):
        raise ValueError(f"promiscuity_score must be finite (got {score!r})")
    return bool(val >= PROMISCUITY_ALERT_THRESHOLD)


def target_specificity(
    lfc_targets: NDArray[Any],
    target_signs: NDArray[Any],
    stage2_l2_norm: NDArray[Any],
    n_genes: int,
    *,
    eps: float = TARGET_SPECIFICITY_EPS,
) -> NDArray[np.float64]:
    """Compute Mode C ``target_specificity_score`` on raw Stage 2 LFCs (``float16 -> float64``).

    Formula (``docs/SCIENTIFIC_METHODOLOGY.md`` Section 3.3):
    ``mean(sign_g * lfc_{k,g} for g in T) / (rms(lfc_{k,g} for g in T^c) + eps)``.
    """
    if isinstance(n_genes, bool) or not isinstance(n_genes, (int, np.integer)):
        raise ValueError(f"n_genes must be an integer (got {n_genes!r})")
    n_genes_int = int(n_genes)
    if isinstance(eps, bool) or not math.isfinite(float(eps)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive (got {eps!r})")

    lfc_t = np.asarray(lfc_targets, dtype=np.float64)
    signs = np.asarray(target_signs, dtype=np.float64)
    l2_norm = np.asarray(stage2_l2_norm, dtype=np.float64)

    if lfc_t.ndim != 2:
        raise ValueError(f"lfc_targets must be 2D of shape (M, T) (got {lfc_t.shape})")
    m, t_count = int(lfc_t.shape[0]), int(lfc_t.shape[1])
    if t_count < 1:
        raise ValueError("At least 1 target gene is required")
    if signs.shape != (t_count,):
        raise ValueError(f"target_signs shape {signs.shape} != ({t_count},)")
    if not bool(np.all((signs == 1.0) | (signs == -1.0))):
        raise ValueError("target_signs entries must be strictly +1 or -1")
    if l2_norm.shape != (m,):
        raise ValueError(f"stage2_l2_norm shape {l2_norm.shape} != ({m},)")
    n_off = n_genes_int - t_count
    if n_off < 1:
        raise ValueError(
            f"n_genes ({n_genes_int}) must strictly exceed number of targets ({t_count})"
        )
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if not bool(np.all(np.isfinite(lfc_t))) or not bool(np.all(np.isfinite(l2_norm))):
        raise ValueError("lfc_targets and stage2_l2_norm must contain only finite values")
    if bool(np.any(l2_norm < 0.0)):
        raise ValueError("stage2_l2_norm must be non-negative")

    mean_target_signal = (lfc_t @ signs) / float(t_count)
    target_sq = np.einsum("ij,ij->i", lfc_t, lfc_t)
    # Clamp tiny negative residuals from float32 L2-norm storage before sqrt.
    off_target_sq = np.maximum(0.0, l2_norm * l2_norm - target_sq)
    off_target_rms = np.sqrt(off_target_sq / float(n_off))
    result: NDArray[np.float64] = np.asarray(
        mean_target_signal / (off_target_rms + float(eps)),
        dtype=np.float64,
    )
    return result


__all__ = [
    "PROMISCUITY_ALERT_THRESHOLD",
    "STRESS_ALERT_Z",
    "STRESS_HIGH_Z",
    "TARGET_SPECIFICITY_EPS",
    "build_toxicity_alert",
    "promiscuity_alert",
    "target_specificity",
]
