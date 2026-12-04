"""Immutable Pydantic v2 data contracts and scientific guardrails for PhenoCel.

This module sits at the bottom of the PhenoCel dependency DAG: it imports ONLY
Python standard library modules and ``pydantic``. Zero I/O, zero NumPy, and
zero PyTorch imports are permitted here.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

Modality = Literal[
    "small_molecule",
    "crispr_knockdown",
    "cytokine",
    "clinical",
    "combinatorial",
]
ContextId = Literal["tahoe_solid", "k562_aligned"]
DecoderName = Literal[
    "tahoe",
    "l1000",
    "emeraldbay",
    "sciplex",
    "hepg2",
    "jurkat",
    "k562",
    "rpe1",
    "norman",
    "vcc",
    "parse",
    "dong",
    "tisch",
]
BackendType = Literal["null", "remote_http", "local_transformers"]
QuantizationType = Literal["bf16", "int8", "nf4", "n/a"]
DomainStatus = Literal["in_distribution", "zero_shot_OOD"]
ToxicitySeverity = Literal["none", "moderate", "high"]
ScreeningMode = Literal[
    "mode_a_phenocopy",
    "mode_b_reversal",
    "mode_c_target_modulation",
]
BasalExprSource = Literal[
    "injected",
    "controls_sample",
    "unavailable_in_v0.1_index",
]

CONTEXT_LINEAGE_MAP: dict[ContextId, str] = {
    "tahoe_solid": "solid_tumor_epithelial (tahoe)",
    "k562_aligned": "erythroleukemia (k562)",
}

RESEARCH_USE_ONLY_NOTICE: str = (
    "Research-Use-Only: PhenoCel outputs are in silico computational hypotheses "
    "generated from google/cellgemma-e4b (~49% biological signal ceiling) and are "
    "NOT intended for clinical diagnosis or medical decision-making. Experimental "
    "wet-lab validation is required."
)

QUANTIZED_PRECISION_WARNING_TEMPLATE: str = (
    "Quantized inference ({quantization}) active: results may exhibit ranking or "
    "LFC fidelity loss relative to bf16 reference."
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_STRICT_FROZEN_CONFIG = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


def _require_non_blank(value: str, field_name: str) -> str:
    """Strip surrounding whitespace and reject empty or whitespace-only strings."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string")
    return stripped


def _require_non_blank_optional(value: str | None, field_name: str) -> str | None:
    """Validate optional string fields when explicitly supplied."""
    if value is None:
        return None
    return _require_non_blank(value, field_name)


class PerturbationSpec(BaseModel):
    """Canonical specification of an atomic or combinatorial perturbation."""

    model_config = _STRICT_FROZEN_CONFIG

    modality: Modality
    context_id: ContextId
    decoder_name: DecoderName
    drug_name: str | None = None
    smiles: str | None = None
    concentration_um: float | None = Field(default=None, gt=0.0)
    gene_symbol: str | None = None
    treatment_name: str | None = None
    components: list[PerturbationSpec] = Field(default_factory=list)

    @field_validator("drug_name", "smiles", "treatment_name", mode="after")
    @classmethod
    def _validate_optional_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        cleaned = _require_non_blank_optional(value, info.field_name or "field")
        if cleaned is not None and ("\n" in cleaned or "\r" in cleaned):
            raise ValueError(f"{info.field_name or 'field'} must be single-line (no newlines)")
        return cleaned

    @field_validator("gene_symbol", mode="after")
    @classmethod
    def _normalize_gene_symbol(cls, value: str | None) -> str | None:
        cleaned = _require_non_blank_optional(value, "gene_symbol")
        if cleaned is not None and ("\n" in cleaned or "\r" in cleaned):
            raise ValueError("gene_symbol must be single-line (no newlines)")
        return cleaned.upper() if cleaned is not None else None

    @model_validator(mode="after")
    def _validate_modality_requirements(self) -> PerturbationSpec:
        if self.modality == "small_molecule":
            if self.drug_name is None or self.smiles is None or self.concentration_um is None:
                raise ValueError(
                    "small_molecule perturbation requires drug_name, smiles, and concentration_um"
                )
        elif self.modality in ("crispr_knockdown", "cytokine"):
            if self.gene_symbol is None:
                raise ValueError(f"{self.modality} perturbation requires gene_symbol")
        elif self.modality == "clinical":
            if self.treatment_name is None:
                raise ValueError("clinical perturbation requires treatment_name")
        elif self.modality == "combinatorial":
            if len(self.components) < 2:
                raise ValueError("combinatorial perturbation requires at least 2 components")
            for idx, component in enumerate(self.components):
                if component.modality == "combinatorial":
                    raise ValueError(
                        f"combinatorial component[{idx}] must be atomic "
                        "(nested combinatorial specs are not allowed)"
                    )
                if component.context_id != self.context_id:
                    raise ValueError(
                        f"combinatorial component[{idx}] context_id ({component.context_id!r}) "
                        f"must match parent context_id ({self.context_id!r})"
                    )
                if component.decoder_name != self.decoder_name:
                    raise ValueError(
                        f"combinatorial component[{idx}] decoder_name "
                        f"({component.decoder_name!r}) must match parent decoder_name "
                        f"({self.decoder_name!r})"
                    )

        if self.modality != "combinatorial" and self.components:
            raise ValueError("components may only be populated when modality == 'combinatorial'")

        return self


PerturbationSpec.model_rebuild()


class ProvenanceBlock(BaseModel):
    """Mandatory reproducibility, precision, and domain-status provenance block."""

    model_config = _STRICT_FROZEN_CONFIG

    model_id: str = "google/cellgemma-e4b"
    model_revision: str
    context_id: ContextId
    cell_lineage: str | None = None
    decoder_name: DecoderName
    backend_type: BackendType
    quantization: QuantizationType
    precision_warning: str | None = None
    domain_status: DomainStatus
    prompt_sha256: str | None = None
    index_version: str | None = None
    concentration_um: float | None = Field(default=None, gt=0.0)
    n_repeats: int = Field(ge=1)
    cache_hit: bool = False
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE)

    @field_validator("model_id", "model_revision", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("cell_lineage", "precision_warning", "index_version", mode="after")
    @classmethod
    def _validate_optional_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")

    @field_validator("prompt_sha256", mode="after")
    @classmethod
    def _validate_prompt_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _SHA256_HEX_RE.match(value):
            raise ValueError(
                "prompt_sha256 must be a 64-character lowercase hexadecimal SHA-256 digest"
            )
        return value

    @model_validator(mode="after")
    def _populate_guardrail_defaults(self) -> ProvenanceBlock:
        if self.cell_lineage is None:
            object.__setattr__(self, "cell_lineage", CONTEXT_LINEAGE_MAP[self.context_id])
        if self.quantization in ("int8", "nf4") and self.precision_warning is None:
            object.__setattr__(
                self,
                "precision_warning",
                QUANTIZED_PRECISION_WARNING_TEMPLATE.format(quantization=self.quantization),
            )
        return self


class ToxicityAlert(BaseModel):
    """Structured cytotoxicity and cellular-stress confounding alert."""

    model_config = _STRICT_FROZEN_CONFIG

    viability_stress_score: float
    severity: ToxicitySeverity
    is_pan_toxic_confounder: bool
    stress_genes_triggered: list[str] = Field(default_factory=list)
    advisory_note: str

    @field_validator("advisory_note", mode="after")
    @classmethod
    def _validate_advisory_note(cls, value: str) -> str:
        return _require_non_blank(value, "advisory_note")


class PerturbationPrediction(BaseModel):
    """Combined Stage 1 (discrete residual) and Stage 2 (continuous LFC) prediction."""

    model_config = _STRICT_FROZEN_CONFIG

    spec: PerturbationSpec
    stage1_up: list[str]
    stage1_down: list[str]
    genes: list[str]
    predicted_lfc: list[float]
    predicted_expr: list[float]
    n_repeats: int = Field(ge=1)
    provenance: ProvenanceBlock
    toxicity: ToxicityAlert

    @model_validator(mode="after")
    def _validate_expression_vectors(self) -> PerturbationPrediction:
        n_genes = len(self.genes)
        if len(self.predicted_lfc) != n_genes or len(self.predicted_expr) != n_genes:
            raise ValueError(
                "genes, predicted_lfc, and predicted_expr must have identical lengths "
                f"(got {n_genes}, {len(self.predicted_lfc)}, {len(self.predicted_expr)})"
            )
        if any(value < 0.0 for value in self.predicted_expr):
            raise ValueError("predicted_expr values must be non-negative (>= 0.0)")
        return self


class MatchResult(BaseModel):
    """Ranked candidate returned by inverse pharmacotranscriptomic screening (Modes A/B/C)."""

    model_config = _STRICT_FROZEN_CONFIG

    perturbation_id: str
    name: str
    modality: Modality
    context_id: ContextId
    concentration_um: float | None = Field(default=None, gt=0.0)
    stage1_xsum: float | None = None
    stage1_xcos: float | None = Field(default=None, ge=-1.0, le=1.0)
    stage2_xsum: float | None = None
    stage2_xcos: float | None = Field(default=None, ge=-1.0, le=1.0)
    stage2_spearman: float | None = Field(default=None, ge=-1.0, le=1.0)
    tau_score: float = Field(ge=-100.0, le=100.0)
    promiscuity_score: float = Field(ge=0.0, le=1.0)
    viability_stress_score: float
    target_specificity_score: float | None = None
    toxicity_alert: ToxicityAlert
    moa: str | None = None
    clinical_phase: str | None = None
    known_targets: list[str] = Field(default_factory=list)
    matched_genes_up: list[str] = Field(default_factory=list)
    matched_genes_down: list[str] = Field(default_factory=list)
    provenance: ProvenanceBlock

    @field_validator("perturbation_id", "name", mode="after")
    @classmethod
    def _validate_identifiers(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("moa", "clinical_phase", mode="after")
    @classmethod
    def _validate_optional_metadata(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")


class TargetDetailModel(BaseModel):
    """Per-target Stage 2 LFC and Stage 1 consensus weight evidence for Mode C."""

    model_config = _STRICT_FROZEN_CONFIG

    gene: str
    desired_sign: Literal[1, -1]
    stage2_lfc: float
    stage1_weight: float

    @field_validator("gene", mode="after")
    @classmethod
    def _normalize_gene(cls, value: str) -> str:
        return _require_non_blank(value, "gene").upper()


class TargetBasalSummary(BaseModel):
    """Basal-expression and catalog Stage 2 LFC distribution summary for a Mode C target."""

    model_config = _STRICT_FROZEN_CONFIG

    gene: str
    desired_direction: Literal["up", "down"]
    basal_mean_expr: float | None = Field(default=None, ge=0.0)
    basal_expressed_frac: float | None = Field(default=None, ge=0.0, le=1.0)
    basal_expr_source: BasalExprSource
    n_catalog_rows_checked: int = Field(ge=0)
    n_negative_lfc_rows: int = Field(ge=0)
    n_positive_lfc_rows: int = Field(ge=0)
    lfc_min: float
    lfc_median: float
    lfc_max: float
    warning: str | None = None

    @field_validator("gene", mode="after")
    @classmethod
    def _normalize_gene(cls, value: str) -> str:
        return _require_non_blank(value, "gene").upper()

    @field_validator("warning", mode="after")
    @classmethod
    def _validate_warning(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "warning")


class CandidateDiagnostic(BaseModel):
    """Per-candidate supplemental diagnostics and canonical chemical identifiers."""

    model_config = _STRICT_FROZEN_CONFIG

    perturbation_id: str
    promiscuity_alert: bool
    smiles_canonical: str | None = None
    inchikey: str | None = None
    aggravated_genes_up: list[str] = Field(default_factory=list)
    aggravated_genes_down: list[str] = Field(default_factory=list)
    target_details: list[TargetDetailModel] = Field(default_factory=list)

    @field_validator("perturbation_id", mode="after")
    @classmethod
    def _validate_perturbation_id(cls, value: str) -> str:
        return _require_non_blank(value, "perturbation_id")

    @field_validator("smiles_canonical", "inchikey", mode="after")
    @classmethod
    def _validate_optional_chem(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")


class SearchDiagnosticsModel(BaseModel):
    """Serializable 1:1 mirror of ``phenocel.scoring.types.SearchDiagnostics``."""

    model_config = _STRICT_FROZEN_CONFIG

    context_id: ContextId
    index_version: str
    mode: Literal["search", "target_modulators"]
    query_origin: Literal[
        "catalog_indexed",
        "external_signature",
        "external_lfc",
        "target_modulation",
    ]
    direction: Literal["mimic", "reverse"] | None = None
    rank_metric: Literal[
        "stage1_xsum",
        "stage1_xcos",
        "stage2_xsum",
        "stage2_xcos",
        "target_specificity",
    ]
    top_n: int | None = None
    tau_calibration_method: Literal[
        "null_quantiles_all_vs_all",
        "same_decoder_catalog_percentile",
    ]
    strict_sign: bool
    max_promiscuity_filter: float | None = Field(default=None, ge=0.0, le=1.0)
    clinical_phases_filter: list[str] | None = None
    modalities_filter: list[Modality] | None = None
    exclude_high_toxicity: bool
    n_candidates_total: int = Field(ge=0)
    n_candidates_eligible: int = Field(ge=0)
    n_returned: int = Field(ge=0)
    n_query_genes_input: int = Field(ge=0)
    n_query_genes_matched: int = Field(ge=0)
    query_coverage: float = Field(ge=0.0, le=1.0)
    n_up_selected: int = Field(ge=0)
    n_down_selected: int = Field(ge=0)
    missing_genes: list[str] = Field(default_factory=list)
    conflicting_genes: list[str] = Field(default_factory=list)
    undersized_signature: bool
    undersized_warning: str | None = None
    background_policy: str
    background_n: int = Field(ge=0)
    mixed_modality_background_diagnostic: dict[str, Any] | None = None
    decoder_background_n: dict[str, int] | None = None
    targets_missing: list[str] = Field(default_factory=list)

    @field_validator("index_version", "background_policy", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("undersized_warning", mode="after")
    @classmethod
    def _validate_undersized_warning(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "undersized_warning")


class ScreeningResponse(BaseModel):
    """Canonical envelope for Modes A, B, and C with mandatory provenance and RUO notice."""

    model_config = _STRICT_FROZEN_CONFIG

    mode: ScreeningMode
    query_summary: str
    results: list[MatchResult]
    candidate_diagnostics: list[CandidateDiagnostic]
    diagnostics: SearchDiagnosticsModel
    target_basal_summaries: list[TargetBasalSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    provenance: ProvenanceBlock
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE)

    @field_validator("query_summary", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @model_validator(mode="after")
    def _validate_diagnostics_alignment(self) -> ScreeningResponse:
        if len(self.candidate_diagnostics) != len(self.results):
            raise ValueError(
                "candidate_diagnostics and results must have identical lengths "
                f"(got {len(self.candidate_diagnostics)} vs {len(self.results)})"
            )
        return self


class SimulationResponse(BaseModel):
    """Canonical envelope for forward perturbation simulation with optional index search."""

    model_config = _STRICT_FROZEN_CONFIG

    prediction: PerturbationPrediction
    search_results: ScreeningResponse | None = None
    cache_hits: int = Field(ge=0)
    cache_misses: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE)

    @field_validator("research_use_only_notice", mode="after")
    @classmethod
    def _validate_ruo(cls, value: str) -> str:
        return _require_non_blank(value, "research_use_only_notice")


class ExplainMatchResponse(BaseModel):
    """Canonical biological explanation envelope for a query-candidate pair."""

    model_config = _STRICT_FROZEN_CONFIG

    context_id: ContextId
    query_label: str
    candidate: MatchResult
    candidate_diagnostic: CandidateDiagnostic
    leading_edge_up: list[str]
    leading_edge_down: list[str]
    aggravated_genes_up: list[str] = Field(default_factory=list)
    aggravated_genes_down: list[str] = Field(default_factory=list)
    broad_hub_metadata: dict[str, Any]
    enrichment: dict[str, Any] | None = None
    literature: dict[str, Any] | None = None
    toxicity_alert: ToxicityAlert
    provenance: ProvenanceBlock
    third_party_privacy_notice: str | None = None
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE)

    @field_validator("query_label", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("third_party_privacy_notice", mode="after")
    @classmethod
    def _validate_privacy_notice(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "third_party_privacy_notice")


class ExportReportResponse(BaseModel):
    """Canonical envelope returned after exporting a self-contained HTML report."""

    model_config = _STRICT_FROZEN_CONFIG

    output_path: str
    title: str
    n_results: int = Field(ge=0)
    context_id: ContextId | None = None
    provenance_summary: dict[str, Any]
    warnings: list[str] = Field(default_factory=list)
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE)

    @field_validator("output_path", "title", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")


__all__ = [
    "BackendType",
    "BasalExprSource",
    "CONTEXT_LINEAGE_MAP",
    "CandidateDiagnostic",
    "ContextId",
    "DecoderName",
    "DomainStatus",
    "ExplainMatchResponse",
    "ExportReportResponse",
    "MatchResult",
    "Modality",
    "PerturbationPrediction",
    "PerturbationSpec",
    "ProvenanceBlock",
    "QUANTIZED_PRECISION_WARNING_TEMPLATE",
    "QuantizationType",
    "RESEARCH_USE_ONLY_NOTICE",
    "ScreeningMode",
    "ScreeningResponse",
    "SearchDiagnosticsModel",
    "SimulationResponse",
    "TargetBasalSummary",
    "TargetDetailModel",
    "ToxicityAlert",
    "ToxicitySeverity",
]
