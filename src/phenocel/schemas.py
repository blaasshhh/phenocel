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


# =============================================================================
# PhenoCel v0.2 Canonical Contracts (Experimental-First, Virtual-Cell-Extended)
# Coexists cleanly with v0.1 schemas above until V2-S6/V2-S7 surface migration.
# =============================================================================

EvidenceTier = Literal[
    "experimental_direct",
    "statistical_transfer_cpu",
    "virtual_cell_gpu",
]
LicenseTier = Literal[
    "commercial_safe",
    "local_import_only",
    "academic_nc",
]
MeasurementStatus = Literal["measured", "not_measured"]
ConfidenceStatus = Literal["high", "moderate", "low", "abstain"]
IndicationContext = Literal["oncology", "non_oncology", "unspecified"]
KinaseFamily = Literal["ser_thr", "tyrosine", "atypical", "non_kinase"]
ViabilitySeverity = Literal["none", "moderate", "high", "not_measured"]
ViabilityExperimentalSource = Literal["emeraldbay_5d", "depmap_prism"]
FunctionalMethod = Literal["ulm", "wmean"]
ArtifactKind = Literal["simulation", "screening", "explanation"]
IdResolutionStatus = Literal[
    "resolved_exact",
    "resolved_prev_symbol",
    "resolved_alias",
    "resolved_ensembl",
    "resolved_uniprot",
    "resolved_entrez",
    "ambiguous",
    "unresolved",
]
ConfidenceReason = Literal[
    "low_gene_overlap",
    "low_dynamic_range",
    "below_null_floor",
    "target_unexpressed",
    "target_not_measured",
    "few_lines_measured",
    "domain_weak_neuro_cardio",
]

RESEARCH_USE_ONLY_NOTICE_V2: str = (
    "Research-Use-Only: PhenoCel v0.2 outputs are computational pharmacotranscriptomic "
    "hypotheses (Experimental-First with optional Virtual-Cell extensions) and are NOT "
    "intended for clinical diagnosis or medical decision-making. Experimental wet-lab "
    "validation is required."
)

MRNA_VS_ENZYMATIC_NOTICE: str = (
    "Mechanistic guardrail: transcriptional mRNA modulation of a single target gene "
    "does NOT equate to direct enzymatic inhibition (e.g., tyrosine kinase inhibitors "
    "such as erlotinib, osimertinib, or gefitinib). For enzymatic inhibitors, use "
    "Mode A (knockdown phenocopy) or Mode B (downstream pathway reversal)."
)


def _validate_non_blank_str_list(values: list[str], field_name: str) -> list[str]:
    return [_require_non_blank(item, field_name) for item in values]


class QueryConfidence(BaseModel):
    """Calibrated per-query confidence and structured abstention block."""

    model_config = _STRICT_FROZEN_CONFIG

    status: ConfidenceStatus
    reasons: list[str] = Field(default_factory=list)
    advisory_note: str

    @field_validator("reasons", mode="after")
    @classmethod
    def _validate_reasons(cls, values: list[str]) -> list[str]:
        return _validate_non_blank_str_list(values, "reasons")

    @field_validator("advisory_note", mode="after")
    @classmethod
    def _validate_advisory_note(cls, value: str) -> str:
        return _require_non_blank(value, "advisory_note")

    @model_validator(mode="after")
    def _validate_abstain_requires_reason(self) -> QueryConfidence:
        if self.status == "abstain" and not self.reasons:
            raise ValueError(
                "QueryConfidence with status='abstain' requires at least one structured reason"
            )
        return self


class PackSummary(BaseModel):
    """Explicit Pack v2 inventory entry returned by ``list_packs`` (Tara contract)."""

    model_config = _STRICT_FROZEN_CONFIG

    pack_id: str
    version: str
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    attribution: str
    n_perturbations: int = Field(ge=0)
    n_genes: int = Field(ge=0)
    cell_lines: list[str] = Field(default_factory=list)
    doses_um: list[float] = Field(default_factory=list)
    layers_available: list[str] = Field(default_factory=list)
    installed_locally: bool
    disk_mb: float | None = Field(default=None, ge=0.0)
    manifest_sha256: str | None = None

    @field_validator(
        "pack_id",
        "version",
        "upstream_license",
        "attribution",
        mode="after",
    )
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("cell_lines", "layers_available", mode="after")
    @classmethod
    def _validate_string_lists(cls, values: list[str], info: ValidationInfo) -> list[str]:
        return _validate_non_blank_str_list(values, info.field_name or "field")

    @field_validator("doses_um", mode="after")
    @classmethod
    def _validate_doses(cls, values: list[float]) -> list[float]:
        for dose in values:
            if dose <= 0.0:
                raise ValueError(f"doses_um values must be strictly positive (got {dose})")
        return values

    @field_validator("manifest_sha256", mode="after")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _SHA256_HEX_RE.match(value):
            raise ValueError(
                "manifest_sha256 must be a 64-character lowercase hexadecimal SHA-256 digest"
            )
        return value


class PackListResponse(BaseModel):
    """Root envelope returned by ``list_packs``."""

    model_config = _STRICT_FROZEN_CONFIG

    packs: list[PackSummary]
    allow_non_commercial: bool = False
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator("research_use_only_notice", mode="after")
    @classmethod
    def _validate_ruo(cls, value: str) -> str:
        return _require_non_blank(value, "research_use_only_notice")


class ProvenanceBlockV2(BaseModel):
    """Root-only v0.2 provenance block (eliminating per-row duplication)."""

    model_config = _STRICT_FROZEN_CONFIG

    pack_id: str
    pack_version: str
    evidence_tier: EvidenceTier
    license_tier: LicenseTier
    upstream_license: str
    cell_lines_scope: list[str] = Field(default_factory=list)
    dose_um: float | None = Field(default=None, gt=0.0)
    predictor_id: str | None = None
    quantization: QuantizationType = "n/a"
    precision_warning: str | None = None
    domain_status: DomainStatus = "in_distribution"
    scoring_method: str
    indication_context: IndicationContext = "unspecified"
    air_gapped: bool = True
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator(
        "pack_id",
        "pack_version",
        "upstream_license",
        "scoring_method",
        "research_use_only_notice",
        mode="after",
    )
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("predictor_id", "precision_warning", mode="after")
    @classmethod
    def _validate_optional_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")

    @field_validator("cell_lines_scope", mode="after")
    @classmethod
    def _validate_cell_lines(cls, values: list[str]) -> list[str]:
        return _validate_non_blank_str_list(values, "cell_lines_scope")

    @model_validator(mode="after")
    def _validate_tier_and_quantization(self) -> ProvenanceBlockV2:
        if self.evidence_tier == "virtual_cell_gpu" and self.predictor_id is None:
            raise ValueError(
                "ProvenanceBlockV2 with evidence_tier='virtual_cell_gpu' requires predictor_id"
            )
        if self.quantization in ("int8", "nf4") and self.precision_warning is None:
            object.__setattr__(
                self,
                "precision_warning",
                QUANTIZED_PRECISION_WARNING_TEMPLATE.format(quantization=self.quantization),
            )
        return self


class ViabilityAssessment(BaseModel):
    """Experimental viability + decoupled Szalai proxy with Tara not_measured semantics."""

    model_config = _STRICT_FROZEN_CONFIG

    viability_status: MeasurementStatus
    experimental_source: ViabilityExperimentalSource | None = None
    viability_score: float | None = None
    selectivity_index: float | None = None
    szalai_acute_stress_z: float | None = None
    szalai_prolif_arrest_z: float | None = None
    severity: ViabilitySeverity
    indication_context: IndicationContext = "unspecified"
    advisory_note: str

    @field_validator("advisory_note", mode="after")
    @classmethod
    def _validate_advisory_note(cls, value: str) -> str:
        return _require_non_blank(value, "advisory_note")

    @model_validator(mode="after")
    def _validate_tara_viability(self) -> ViabilityAssessment:
        if self.viability_status == "not_measured":
            if (
                self.experimental_source is not None
                or self.viability_score is not None
                or self.selectivity_index is not None
            ):
                raise ValueError(
                    "Tara rule violation: viability_status='not_measured' requires "
                    "experimental_source, viability_score, and selectivity_index to be None"
                )
        else:
            if self.experimental_source is None or self.viability_score is None:
                raise ValueError(
                    "viability_status='measured' requires experimental_source and viability_score"
                )
            if self.severity == "not_measured":
                raise ValueError(
                    "viability_status='measured' cannot carry severity='not_measured'"
                )
        return self


class MultiLineConsensus(BaseModel):
    """Multi-cell-line consensus statistics honoring Tara measured-only denominators."""

    model_config = _STRICT_FROZEN_CONFIG

    n_lines_measured: int = Field(ge=0)
    n_lines_supporting: int = Field(ge=0)
    support_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    sign_agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    organ_scope: str

    @field_validator("organ_scope", mode="after")
    @classmethod
    def _validate_organ_scope(cls, value: str) -> str:
        return _require_non_blank(value, "organ_scope")

    @model_validator(mode="after")
    def _validate_tara_consensus(self) -> MultiLineConsensus:
        if self.n_lines_supporting > self.n_lines_measured:
            raise ValueError(
                f"n_lines_supporting ({self.n_lines_supporting}) cannot exceed "
                f"n_lines_measured ({self.n_lines_measured})"
            )
        if self.n_lines_measured == 0 and (
            self.support_fraction is not None or self.sign_agreement is not None
        ):
            raise ValueError(
                "Tara rule violation: support_fraction and sign_agreement must be None "
                "when n_lines_measured == 0"
            )
        return self


class FunctionalPathwayResult(BaseModel):
    """Offline pure-NumPy ULM/WMean pathway activity record with Tara status."""

    model_config = _STRICT_FROZEN_CONFIG

    pathway_id: str
    pathway_name: str
    collection: str
    method: FunctionalMethod
    status: MeasurementStatus
    score: float | None = None
    p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    fdr_bh: float | None = Field(default=None, ge=0.0, le=1.0)
    n_genes_measured: int = Field(ge=0)
    n_genes_total: int = Field(ge=1)

    @field_validator("pathway_id", "pathway_name", "collection", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @model_validator(mode="after")
    def _validate_tara_pathway(self) -> FunctionalPathwayResult:
        if self.n_genes_measured > self.n_genes_total:
            raise ValueError(
                f"n_genes_measured ({self.n_genes_measured}) cannot exceed "
                f"n_genes_total ({self.n_genes_total})"
            )
        if self.n_genes_measured == 0 and self.status == "measured":
            raise ValueError(
                "Tara rule violation: status='measured' requires n_genes_measured >= 1"
            )
        if self.status == "not_measured":
            if self.score is not None or self.p_value is not None or self.fdr_bh is not None:
                raise ValueError(
                    "Tara rule violation: status='not_measured' requires score, p_value, "
                    "and fdr_bh to be None"
                )
        elif self.score is None:
            raise ValueError("status='measured' requires a finite score")
        return self


class MatchResultV2(BaseModel):
    """Compact v0.2 ranked candidate row (zero per-row ProvenanceBlock duplication)."""

    model_config = _STRICT_FROZEN_CONFIG

    perturbation_id: str
    name: str
    modality: Modality
    evidence_tier: EvidenceTier
    dose_um: float | None = Field(default=None, gt=0.0)
    tau_score: float = Field(ge=-100.0, le=100.0)
    raw_score: float
    fdr_bh: float | None = Field(default=None, ge=0.0, le=1.0)
    promiscuity_score: float | None = Field(default=None, ge=0.0, le=1.0)
    consensus: MultiLineConsensus | None = None
    viability: ViabilityAssessment
    target_specificity_score: float | None = None
    scaffold_cluster_id: str | None = None
    cluster_size: int = Field(default=1, ge=1)
    moa: str | None = None
    clinical_phase: str | None = None
    known_targets: list[str] = Field(default_factory=list)
    known_target_uniprot_ids: dict[str, list[str]] = Field(default_factory=dict)
    known_target_kinase_families: dict[str, KinaseFamily] = Field(default_factory=dict)
    smiles_canonical: str | None = None
    inchikey: str | None = None
    n_genes_measured: int = Field(ge=0)
    matched_genes_up: list[str] = Field(default_factory=list)
    matched_genes_down: list[str] = Field(default_factory=list)
    aggravated_genes_up: list[str] = Field(default_factory=list)
    aggravated_genes_down: list[str] = Field(default_factory=list)

    @field_validator("perturbation_id", "name", mode="after")
    @classmethod
    def _validate_identifiers(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator(
        "scaffold_cluster_id",
        "moa",
        "clinical_phase",
        "smiles_canonical",
        "inchikey",
        mode="after",
    )
    @classmethod
    def _validate_optional_metadata(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")


class TargetBasalSummaryV2(BaseModel):
    """Mode C target summary honoring Tara not_measured != 0.0 and mRNA != TKI notice."""

    model_config = _STRICT_FROZEN_CONFIG

    gene: str
    uniprot_id: str | None = None
    kinase_family: KinaseFamily = "non_kinase"
    desired_direction: Literal["up", "down"]
    basal_status: MeasurementStatus
    basal_mean_expr: float | None = Field(default=None, ge=0.0)
    basal_expressed_frac: float | None = Field(default=None, ge=0.0, le=1.0)
    n_catalog_measured: int = Field(ge=0)
    lfc_min: float | None = None
    lfc_max: float | None = None
    low_dynamic_range_alert: bool = False
    mrna_vs_enzymatic_notice: str = Field(default=MRNA_VS_ENZYMATIC_NOTICE)

    @field_validator("gene", mode="after")
    @classmethod
    def _normalize_gene(cls, value: str) -> str:
        return _require_non_blank(value, "gene").upper()

    @field_validator("uniprot_id", mode="after")
    @classmethod
    def _validate_uniprot(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "uniprot_id")

    @field_validator("mrna_vs_enzymatic_notice", mode="after")
    @classmethod
    def _validate_notice(cls, value: str) -> str:
        return _require_non_blank(value, "mrna_vs_enzymatic_notice")

    @model_validator(mode="after")
    def _validate_tara_target_summary(self) -> TargetBasalSummaryV2:
        if self.basal_status == "not_measured":
            if self.basal_mean_expr is not None or self.basal_expressed_frac is not None:
                raise ValueError(
                    "Tara rule violation: basal_status='not_measured' requires "
                    "basal_mean_expr and basal_expressed_frac to be None"
                )
        elif self.basal_mean_expr is None:
            raise ValueError("basal_status='measured' requires basal_mean_expr")

        if self.n_catalog_measured == 0:
            if self.lfc_min is not None or self.lfc_max is not None:
                raise ValueError(
                    "Tara rule violation: lfc_min and lfc_max must be None when "
                    "n_catalog_measured == 0"
                )
        else:
            if self.lfc_min is None or self.lfc_max is None:
                raise ValueError(
                    "lfc_min and lfc_max are required when n_catalog_measured > 0"
                )
            if self.lfc_min > self.lfc_max:
                raise ValueError(
                    f"lfc_min ({self.lfc_min}) cannot exceed lfc_max ({self.lfc_max})"
                )
        return self


class ArtifactHandle(BaseModel):
    """Compact MCP v2 session handle replacing raw 19,720-gene payload dumps."""

    model_config = _STRICT_FROZEN_CONFIG

    artifact_id: str
    kind: ArtifactKind
    n_genes_measured: int = Field(ge=0)
    top_up: list[str] = Field(default_factory=list)
    top_down: list[str] = Field(default_factory=list)
    expires_policy: str
    evidence_tier: EvidenceTier

    @field_validator("artifact_id", "expires_policy", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")


class IdMappingEntry(BaseModel):
    """Single identifier resolution outcome from ``phenocel.ids``."""

    model_config = _STRICT_FROZEN_CONFIG

    query_id: str
    hgnc_symbol: str | None = None
    status: IdResolutionStatus
    candidates: list[str] = Field(default_factory=list)
    uniprot_ids: list[str] = Field(default_factory=list)
    kinase_family: KinaseFamily | None = None

    @field_validator("query_id", mode="after")
    @classmethod
    def _validate_query_id(cls, value: str) -> str:
        return _require_non_blank(value, "query_id")

    @field_validator("hgnc_symbol", mode="after")
    @classmethod
    def _validate_hgnc(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "hgnc_symbol")

    @model_validator(mode="after")
    def _validate_resolution_consistency(self) -> IdMappingEntry:
        if self.status in ("ambiguous", "unresolved"):
            if self.hgnc_symbol is not None:
                raise ValueError(f"status={self.status!r} must have hgnc_symbol=None")
            if self.status == "ambiguous" and len(self.candidates) < 2:
                raise ValueError("status='ambiguous' requires at least 2 candidate symbols")
        elif self.hgnc_symbol is None:
            raise ValueError(f"status={self.status!r} requires a resolved hgnc_symbol")
        return self


class IdMappingReport(BaseModel):
    """Auditable identifier-resolution summary attached to v0.2 responses and I/O."""

    model_config = _STRICT_FROZEN_CONFIG

    input_namespace: str = "auto"
    n_input: int = Field(ge=0)
    n_resolved_exact: int = Field(default=0, ge=0)
    n_resolved_prev_symbol: int = Field(default=0, ge=0)
    n_resolved_alias: int = Field(default=0, ge=0)
    n_resolved_ensembl: int = Field(default=0, ge=0)
    n_resolved_uniprot: int = Field(default=0, ge=0)
    n_resolved_entrez: int = Field(default=0, ge=0)
    n_ambiguous: int = Field(default=0, ge=0)
    n_unresolved: int = Field(default=0, ge=0)
    ambiguous_ids: dict[str, list[str]] = Field(default_factory=dict)
    unresolved_ids: list[str] = Field(default_factory=list)
    duplicate_genes_collapsed: dict[str, int] = Field(default_factory=dict)

    @field_validator("input_namespace", mode="after")
    @classmethod
    def _validate_namespace(cls, value: str) -> str:
        return _require_non_blank(value, "input_namespace")

    @property
    def n_resolved(self) -> int:
        return (
            self.n_resolved_exact
            + self.n_resolved_prev_symbol
            + self.n_resolved_alias
            + self.n_resolved_ensembl
            + self.n_resolved_uniprot
            + self.n_resolved_entrez
        )

    @model_validator(mode="after")
    def _validate_counts_accounting(self) -> IdMappingReport:
        accounted = self.n_resolved + self.n_ambiguous + self.n_unresolved
        if accounted != self.n_input:
            raise ValueError(
                f"IdMappingReport accounting mismatch: resolved({self.n_resolved}) + "
                f"ambiguous({self.n_ambiguous}) + unresolved({self.n_unresolved}) "
                f"= {accounted} != n_input({self.n_input})"
            )
        return self


class PerturbationSpecV2(BaseModel):
    """Context-agnostic v0.2 perturbation spec supporting open Pack IDs and cell lines."""

    model_config = _STRICT_FROZEN_CONFIG

    modality: Modality
    pack_id: str
    cell_line: str | None = None
    decoder_name: str | None = None
    drug_name: str | None = None
    smiles: str | None = None
    concentration_um: float | None = Field(default=None, gt=0.0)
    gene_symbol: str | None = None
    treatment_name: str | None = None
    components: list[PerturbationSpecV2] = Field(default_factory=list)

    @field_validator("pack_id", mode="after")
    @classmethod
    def _validate_pack_id(cls, value: str) -> str:
        cleaned = _require_non_blank(value, "pack_id")
        if "\n" in cleaned or "\r" in cleaned:
            raise ValueError("pack_id must be single-line (no newlines)")
        return cleaned

    @field_validator(
        "cell_line",
        "decoder_name",
        "drug_name",
        "smiles",
        "treatment_name",
        mode="after",
    )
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
    def _validate_modality_requirements(self) -> PerturbationSpecV2:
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
                if component.pack_id != self.pack_id:
                    raise ValueError(
                        f"combinatorial component[{idx}] pack_id ({component.pack_id!r}) "
                        f"must match parent pack_id ({self.pack_id!r})"
                    )
                if component.cell_line != self.cell_line:
                    raise ValueError(
                        f"combinatorial component[{idx}] cell_line ({component.cell_line!r}) "
                        f"must match parent cell_line ({self.cell_line!r})"
                    )

        if self.modality != "combinatorial" and self.components:
            raise ValueError("components may only be populated when modality == 'combinatorial'")
        return self


PerturbationSpecV2.model_rebuild()


class ScreeningResponseV2(BaseModel):
    """Canonical v0.2 root envelope for Modes A, B, and C with Abstain & Tara guards."""

    model_config = _STRICT_FROZEN_CONFIG

    mode: ScreeningMode
    query_summary: str
    results: list[MatchResultV2]
    confidence: QueryConfidence
    allow_low_signal: bool = False
    n_genes_input: int = Field(ge=0)
    n_genes_measured: int = Field(ge=0)
    query_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    not_measured_genes: list[str] = Field(default_factory=list)
    id_mapping_report: IdMappingReport | None = None
    functional_pathways: list[FunctionalPathwayResult] = Field(default_factory=list)
    target_basal_summaries: list[TargetBasalSummaryV2] = Field(default_factory=list)
    artifact_id: str | None = None
    warnings: list[str] = Field(default_factory=list)
    provenance: ProvenanceBlockV2
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator("query_summary", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("artifact_id", mode="after")
    @classmethod
    def _validate_artifact_id(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "artifact_id")

    @model_validator(mode="after")
    def _validate_abstain_and_coverage(self) -> ScreeningResponseV2:
        if (
            self.confidence.status == "abstain"
            and not self.allow_low_signal
            and len(self.results) > 0
        ):
            raise ValueError(
                "ScreeningResponseV2 with confidence.status='abstain' must return empty "
                "results unless allow_low_signal=True"
            )
        if self.n_genes_measured > self.n_genes_input:
            raise ValueError(
                f"n_genes_measured ({self.n_genes_measured}) cannot exceed "
                f"n_genes_input ({self.n_genes_input})"
            )
        if self.n_genes_input == 0 and self.query_coverage is not None:
            raise ValueError(
                "Tara rule violation: query_coverage must be None when n_genes_input == 0"
            )
        return self


class SimulationSummaryResponse(BaseModel):
    """Compact MCP v2 simulation response carrying an ``ArtifactHandle`` (<= 4 KB)."""

    model_config = _STRICT_FROZEN_CONFIG

    artifact_handle: ArtifactHandle
    spec: PerturbationSpecV2
    confidence: QueryConfidence
    viability: ViabilityAssessment
    search_summary: ScreeningResponseV2 | None = None
    cache_hits: int = Field(ge=0)
    cache_misses: int = Field(ge=0)
    warnings: list[str] = Field(default_factory=list)
    provenance: ProvenanceBlockV2
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator("research_use_only_notice", mode="after")
    @classmethod
    def _validate_ruo(cls, value: str) -> str:
        return _require_non_blank(value, "research_use_only_notice")


class ExplainMatchResponseV2(BaseModel):
    """Canonical v0.2 O(1) biological explanation envelope for Modes A, B, and C."""

    model_config = _STRICT_FROZEN_CONFIG

    mode: ScreeningMode
    query_label: str
    candidate: MatchResultV2
    confidence: QueryConfidence
    leading_edge_up: list[str] = Field(default_factory=list)
    leading_edge_down: list[str] = Field(default_factory=list)
    aggravated_genes_up: list[str] = Field(default_factory=list)
    aggravated_genes_down: list[str] = Field(default_factory=list)
    functional_pathways: list[FunctionalPathwayResult] = Field(default_factory=list)
    target_basal_summaries: list[TargetBasalSummaryV2] = Field(default_factory=list)
    compound_metadata: dict[str, Any] = Field(default_factory=dict)
    enrichment_external: dict[str, Any] | None = None
    literature_external: dict[str, Any] | None = None
    id_mapping_report: IdMappingReport | None = None
    artifact_id: str | None = None
    third_party_privacy_notice: str | None = None
    provenance: ProvenanceBlockV2
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator("query_label", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("artifact_id", "third_party_privacy_notice", mode="after")
    @classmethod
    def _validate_optional_text(cls, value: str | None, info: ValidationInfo) -> str | None:
        return _require_non_blank_optional(value, info.field_name or "field")


class ExportReportResponseV2(BaseModel):
    """Canonical v0.2 sandboxed HTML report export envelope."""

    model_config = _STRICT_FROZEN_CONFIG

    output_path: str
    title: str
    n_results: int = Field(ge=0)
    artifact_id: str | None = None
    confidence: QueryConfidence | None = None
    provenance: ProvenanceBlockV2
    warnings: list[str] = Field(default_factory=list)
    research_use_only_notice: str = Field(default=RESEARCH_USE_ONLY_NOTICE_V2)

    @field_validator("output_path", "title", "research_use_only_notice", mode="after")
    @classmethod
    def _validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _require_non_blank(value, info.field_name or "field")

    @field_validator("artifact_id", mode="after")
    @classmethod
    def _validate_artifact_id(cls, value: str | None) -> str | None:
        return _require_non_blank_optional(value, "artifact_id")


__all__ = [
    "ArtifactHandle",
    "ArtifactKind",
    "BackendType",
    "BasalExprSource",
    "CONTEXT_LINEAGE_MAP",
    "CandidateDiagnostic",
    "ConfidenceReason",
    "ConfidenceStatus",
    "ContextId",
    "DecoderName",
    "DomainStatus",
    "EvidenceTier",
    "ExplainMatchResponse",
    "ExplainMatchResponseV2",
    "ExportReportResponse",
    "ExportReportResponseV2",
    "FunctionalMethod",
    "FunctionalPathwayResult",
    "IdMappingEntry",
    "IdMappingReport",
    "IdResolutionStatus",
    "IndicationContext",
    "KinaseFamily",
    "LicenseTier",
    "MRNA_VS_ENZYMATIC_NOTICE",
    "MatchResult",
    "MatchResultV2",
    "MeasurementStatus",
    "Modality",
    "MultiLineConsensus",
    "PackListResponse",
    "PackSummary",
    "PerturbationPrediction",
    "PerturbationSpec",
    "PerturbationSpecV2",
    "ProvenanceBlock",
    "ProvenanceBlockV2",
    "QUANTIZED_PRECISION_WARNING_TEMPLATE",
    "QuantizationType",
    "QueryConfidence",
    "RESEARCH_USE_ONLY_NOTICE",
    "RESEARCH_USE_ONLY_NOTICE_V2",
    "ScreeningMode",
    "ScreeningResponse",
    "ScreeningResponseV2",
    "SearchDiagnosticsModel",
    "SimulationResponse",
    "SimulationSummaryResponse",
    "TargetBasalSummary",
    "TargetBasalSummaryV2",
    "TargetDetailModel",
    "ToxicityAlert",
    "ToxicitySeverity",
    "ViabilityAssessment",
    "ViabilityExperimentalSource",
    "ViabilitySeverity",
]
