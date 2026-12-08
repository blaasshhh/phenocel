export type ContextId = "tahoe_solid" | "k562_aligned";
export type Modality =
  | "small_molecule"
  | "crispr_knockdown"
  | "cytokine"
  | "clinical"
  | "combinatorial";
export type ToxicitySeverity = "none" | "moderate" | "high";
export type ScreeningMode =
  | "mode_a_phenocopy"
  | "mode_b_reversal"
  | "mode_c_target_modulation";
export type Direction = "mimic" | "reverse";
export type TargetDirection = "up" | "down";
export type RankMetric =
  | "stage1_xsum"
  | "stage1_xcos"
  | "stage2_xsum"
  | "stage2_xcos";
export type ThemeMode = "stone" | "obsidian";

export interface ProvenanceBlock {
  model_id: string;
  model_revision: string;
  context_id: ContextId;
  cell_lineage: string | null;
  decoder_name: string;
  backend_type: "null" | "remote_http" | "local_transformers";
  quantization: "bf16" | "int8" | "nf4" | "n/a";
  precision_warning: string | null;
  domain_status: "in_distribution" | "zero_shot_OOD";
  prompt_sha256: string | null;
  index_version: string | null;
  concentration_um: number | null;
  n_repeats: number;
  cache_hit: boolean;
  timestamp_utc: string;
  research_use_only_notice: string;
}

export interface ToxicityAlert {
  viability_stress_score: number;
  severity: ToxicitySeverity;
  is_pan_toxic_confounder: boolean;
  stress_genes_triggered: string[];
  advisory_note: string;
}

export interface MatchResult {
  perturbation_id: string;
  name: string;
  modality: Modality;
  context_id: ContextId;
  concentration_um: number | null;
  stage1_xsum: number | null;
  stage1_xcos: number | null;
  stage2_xsum: number | null;
  stage2_xcos: number | null;
  stage2_spearman: number | null;
  tau_score: number;
  promiscuity_score: number;
  viability_stress_score: number;
  target_specificity_score: number | null;
  toxicity_alert: ToxicityAlert;
  moa: string | null;
  clinical_phase: string | null;
  known_targets: string[];
  matched_genes_up: string[];
  matched_genes_down: string[];
  provenance: ProvenanceBlock;
}

export interface TargetDetailModel {
  gene: string;
  desired_sign: 1 | -1;
  stage2_lfc: number;
  stage1_weight: number;
}

export interface TargetBasalSummary {
  gene: string;
  desired_direction: TargetDirection;
  basal_mean_expr: number | null;
  basal_expressed_frac: number | null;
  basal_expr_source: "injected" | "controls_sample" | "unavailable_in_v0.1_index";
  n_catalog_rows_checked: number;
  n_negative_lfc_rows: number;
  n_positive_lfc_rows: number;
  lfc_min: number;
  lfc_median: number;
  lfc_max: number;
  warning: string | null;
}

export interface CandidateDiagnostic {
  perturbation_id: string;
  promiscuity_alert: boolean;
  smiles_canonical: string | null;
  inchikey: string | null;
  aggravated_genes_up: string[];
  aggravated_genes_down: string[];
  target_details: TargetDetailModel[];
}

export interface SearchDiagnosticsModel {
  context_id: ContextId;
  index_version: string;
  mode: "search" | "target_modulators";
  query_origin:
    | "catalog_indexed"
    | "external_signature"
    | "external_lfc"
    | "target_modulation";
  direction: Direction | null;
  rank_metric:
    | "stage1_xsum"
    | "stage1_xcos"
    | "stage2_xsum"
    | "stage2_xcos"
    | "target_specificity";
  top_n: number | null;
  tau_calibration_method:
    | "null_quantiles_all_vs_all"
    | "same_decoder_catalog_percentile";
  strict_sign: boolean;
  max_promiscuity_filter: number | null;
  clinical_phases_filter: string[] | null;
  modalities_filter: Modality[] | null;
  exclude_high_toxicity: boolean;
  n_candidates_total: number;
  n_candidates_eligible: number;
  n_returned: number;
  n_query_genes_input: number;
  n_query_genes_matched: number;
  query_coverage: number;
  n_up_selected: number;
  n_down_selected: number;
  missing_genes: string[];
  conflicting_genes: string[];
  undersized_signature: boolean;
  undersized_warning: string | null;
  background_policy: string;
  background_n: number;
  mixed_modality_background_diagnostic: Record<string, unknown> | null;
  decoder_background_n: Record<string, number> | null;
  targets_missing: string[];
}

export interface ScreeningResponse {
  mode: ScreeningMode;
  query_summary: string;
  results: MatchResult[];
  candidate_diagnostics: CandidateDiagnostic[];
  diagnostics: SearchDiagnosticsModel;
  target_basal_summaries: TargetBasalSummary[];
  warnings: string[];
  provenance: ProvenanceBlock;
  research_use_only_notice: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  offline: boolean;
  contexts_ready: ContextId[];
  spatial_sources: Record<string, string>;
  torch_loaded: boolean;
  research_use_only_notice: string;
}

export interface SpatialMeta {
  algorithm: string;
  params: {
    modality_centering?: string;
    stage1_weight?: number;
    stage2_weight?: number;
    metric?: string;
    n_neighbors?: number;
    min_dist?: number;
    [key: string]: unknown;
  };
  quality_metrics: Record<string, unknown>;
  spatial_source: "precomputed_umap_3d" | "runtime_svd_fallback";
}

export interface ManifestSummary {
  cell_lineage: string;
  umi_scale: number | Record<string, unknown> | null;
  n_perturbations: number;
  n_drugs: number;
  n_crispr: number;
  n_genes: number;
  concentration_um: number | null;
  n_repeats: number | null;
  model_id: string;
  model_revision: string | null;
  index_version: string;
  szalai_panel: Record<string, unknown> | null;
}

export interface CatalogResponse {
  context_id: ContextId;
  n_points: number;
  perturbation_id: string[];
  name: string[];
  modality: Modality[];
  moa: (string | null)[];
  moa_group: string[];
  clinical_phase: (string | null)[];
  viability_stress_score: number[];
  promiscuity_score: number[];
  smiles_canonical: (string | null)[];
  inchikey: (string | null)[];
  x: number[];
  y: number[];
  z: number[];
  crispr_genes: string[];
  gene_vocab: string[];
  spatial_meta: SpatialMeta;
  manifest_summary: ManifestSummary;
  guardrail_thresholds: {
    stress_alert_z: number;
    stress_high_z: number;
    promiscuity_alert_threshold: number;
  };
  research_use_only_notice: string;
}

export interface SearchRequest {
  context_id: ContextId;
  gene_symbol?: string | null;
  perturbation_id?: string | null;
  direction?: Direction;
  top_k?: number;
  rank_metric?: RankMetric;
  top_n?: 100 | 150;
  strict_sign?: boolean;
  max_promiscuity?: number | null;
  modalities?: Modality[] | null;
  clinical_phases?: string[] | null;
  exclude_high_toxicity?: boolean;
  max_matched_genes?: number;
}

export interface SearchResponse {
  screening: ScreeningResponse;
  query_row_index: number;
  query_coords: [number, number, number];
  elapsed_ms: number;
}

export interface DiseasePole {
  coords: [number, number, number];
  radius: number;
  method: "connectivity_weighted_mimic_barycenter" | "antipodal_reverser_pole";
  n_anchors: number;
  anchor_ids: string[];
  disclosure: string;
}

export interface CohortPresetMeta {
  cohort_id: string;
  disease_name: string | null;
  context_id: ContextId | null;
  lineage_group: string | null;
  creeds_id: string | null;
  geo_id: string | null;
  mondo_id: string | null;
  do_id: string | null;
  cell_type: string | null;
  n_ctrl: number | null;
  n_pert: number | null;
  n_up: number;
  n_down: number;
  n_approved_gt: number;
  n_phase3_plus_gt: number;
}

export interface CrossLineageSummary {
  sibling_context_id: ContextId;
  available: boolean;
  top_hits: {
    name: string;
    perturbation_id: string;
    tau_score: number;
    severity: ToxicitySeverity;
  }[];
  overlap_in_top_k: number;
  overlap_perturbation_ids: string[];
  coverage: number;
}

export interface ReverseRequest {
  context_id?: ContextId | null;
  cohort_id?: string | null;
  up_genes?: string[] | null;
  down_genes?: string[] | null;
  lfc_map?: Record<string, number> | null;
  direction?: Direction;
  top_k?: number;
  rank_metric?: RankMetric;
  top_n?: 100 | 150;
  strict_sign?: boolean;
  max_promiscuity?: number | null;
  modalities?: Modality[] | null;
  clinical_phases?: string[] | null;
  exclude_high_toxicity?: boolean;
  max_matched_genes?: number;
  include_cross_lineage_check?: boolean;
}

export interface ReverseResponse {
  screening: ScreeningResponse;
  disease_pole: DiseasePole;
  cohort_meta: CohortPresetMeta | null;
  cross_lineage_summary: CrossLineageSummary | null;
  elapsed_ms: number;
}

export interface TargetRequest {
  context_id: ContextId;
  target_genes: string[] | Record<string, TargetDirection | 1 | -1>;
  direction?: TargetDirection;
  top_k?: number;
  strict_sign?: boolean;
  min_specificity?: number | null;
  max_promiscuity?: number | null;
  modalities?: Modality[] | null;
  clinical_phases?: string[] | null;
  exclude_high_toxicity?: boolean;
}

export interface DecisionCube {
  target_lfc: number[];
  target_specificity: number[];
  viability_stress_score: number[];
  x_norm: number[];
  y_norm: number[];
  z_norm: number[];
  is_eligible_modality: boolean[];
  active_decoder: string | null;
  x_zero_norm: number;
  z_alert_norm: number;
  z_high_norm: number;
  x_axis_label: string;
  axis_ranges: {
    x: [number, number];
    y: [number, number];
    z: [number, number];
  };
  soft_clamp_blocked: boolean;
  all_targets_missing: boolean;
}

export interface TargetResponse {
  screening: ScreeningResponse;
  decision_cube: DecisionCube;
  elapsed_ms: number;
}

export interface ExplainRequest {
  candidate_id: string;
  context_id: ContextId;
  cohort_id?: string | null;
  gene_symbol?: string | null;
  perturbation_id?: string | null;
  up_genes?: string[] | null;
  down_genes?: string[] | null;
  lfc_map?: Record<string, number> | null;
  direction?: Direction | null;
  rank_metric?: RankMetric;
  top_n?: 100 | 150;
  enrichment_provider?: "enrichr" | "gprofiler" | "none";
  enrichr_library?: string;
  enrichment_top_n?: number;
  include_literature?: boolean;
  literature_page_size?: number;
  max_leading_edge?: number;
}

export interface EnrichmentTerm {
  source: string;
  term_name: string;
  p_value: number;
  adjusted_p_value: number | null;
  term_id: string | null;
  odds_ratio: number | null;
  combined_score: number | null;
  rank: number | null;
  overlapping_genes: string[];
  intersection_size: number | null;
  term_size: number | null;
  query_size: number | null;
  significant: boolean | null;
}

export interface EnrichmentPayload {
  provider: "enrichr" | "gprofiler";
  status: string;
  query_genes: string[];
  terms: EnrichmentTerm[];
  from_cache: boolean;
  source_version: string | null;
  library_or_sources: string[];
  error_message: string | null;
  privacy_notice?: string;
}

export interface LiteratureHit {
  record_id: string;
  source: string;
  title: string;
  pmid: string | null;
  pub_year: number | null;
  doi: string | null;
  journal_title: string | null;
  author_string: string | null;
}

export interface LiteraturePayload {
  provider?: string;
  status: string;
  query?: string;
  hit_count?: number | null;
  hits: LiteratureHit[];
  from_cache?: boolean;
  error_message?: string | null;
}

export interface ExplainMatchResponse {
  context_id: ContextId;
  query_label: string;
  candidate: MatchResult;
  candidate_diagnostic: CandidateDiagnostic;
  leading_edge_up: string[];
  leading_edge_down: string[];
  aggravated_genes_up: string[];
  aggravated_genes_down: string[];
  broad_hub_metadata: Record<string, unknown>;
  enrichment: EnrichmentPayload | null;
  literature: LiteraturePayload | null;
  toxicity_alert: ToxicityAlert;
  provenance: ProvenanceBlock;
  third_party_privacy_notice: string | null;
  research_use_only_notice: string;
}

export interface GeneConstellationNode {
  gene: string;
  role:
    | "leading_edge_up"
    | "leading_edge_down"
    | "aggravated_up"
    | "aggravated_down"
    | "szalai_stress";
  stage1_weight: number;
  stage2_lfc: number;
  is_szalai_stress: boolean;
}

export interface ExplainResponse {
  explanation: ExplainMatchResponse;
  gene_constellation: GeneConstellationNode[];
  stringdb_url: string;
  elapsed_ms: number;
}

export interface ExportHtmlRequest {
  payload: ScreeningResponse;
  title: string;
  explanation?: ExplainMatchResponse | null;
  filename?: string | null;
}

// Benchmarks summary shapes (1:1 with app/api.py::_extract_benchmarks_summary)
export interface B1EvalScalar {
  macro_auroc?: number;
  macro_mrr?: number;
  macro_recall_at_10?: number;
  macro_hit_at_10?: number;
  query_mean_auroc?: number;
  query_mean_mrr?: number;
  query_mean_recall_at_10?: number;
  n_queries?: number;
  n_classes?: number;
  n_pool?: number;
}

export interface B1StratumEntry {
  n_stratum_drugs: number;
  stage1_xsum_n150_tau: {
    exact_moa_ge2?: B1EvalScalar | null;
    atomic_moa_list_ge2?: B1EvalScalar | null;
  };
  naive_full_cosine_raw_lfc: {
    exact_moa_ge2?: B1EvalScalar | null;
    atomic_moa_list_ge2?: B1EvalScalar | null;
  };
}

export interface LineageSummaryBlock {
  mrr_best_inhibitor?: number;
  mrr_mean_inhibitor?: number;
  tau_gt_80_rate?: number;
  median_best_rank?: number;
  median_best_percentile?: number;
  median_best_tau?: number;
  top_10_rate?: number;
  top_5pct_rate?: number;
}

export interface LineagePairBlock {
  aligned_summary: LineageSummaryBlock;
  misaligned_summary: LineageSummaryBlock;
  mrr_best_ratio_aligned_over_misaligned: number | null;
  wilcoxon_best_rank?: {
    pvalue_one_sided_less?: number;
    n_improved?: number;
    n_pairs?: number;
    median_delta_aligned_minus_misaligned?: number;
  };
  wilcoxon_mean_rank?: {
    pvalue_one_sided_less?: number;
    n_improved?: number;
    n_pairs?: number;
  };
}

export interface LincsAxisRow {
  axis_id: string;
  axis_label: string;
  genes: string[];
  phenocel_best_rank: number;
  phenocel_best_percentile: number;
  lincs_top150_best_rank: number;
  lincs_top150_best_percentile: number;
  lincs_top250_best_rank: number;
  lincs_top250_best_percentile: number;
  winner_vs_top150: "phenocel" | "sigcom_lincs" | "tie";
  winner_vs_top250: "phenocel" | "sigcom_lincs" | "tie";
}

export interface ModeBMethodMetrics {
  auroc?: number;
  best_rank?: number;
  hit_at_25?: number;
  hit_at_50?: number;
  recall_at_25?: number;
  recall_at_50?: number;
  median_percentile?: number;
  median_rank?: number;
  n_cohorts?: number;
}

export interface ModeBToxAuditEntry {
  frac_szalai_moderate_or_high_z_gt_2?: number;
  frac_szalai_high_z_gt_3?: number;
  frac_cytotoxic_moa?: number;
  frac_high_promiscuity_gt_015?: number;
  mean_viability_stress_score?: number;
}

export interface Gate5ConfigEntry {
  primary_pds_residual_delta: {
    weighted_mean_pds_l1: number | null;
    weighted_mean_pds_cosine: number | null;
    weighted_top1_accuracy_l1: number | null;
    weighted_top1_accuracy_cosine: number | null;
    per_stratum?: Record<string, { pds_l1?: number; pds_cosine?: number }>;
  };
  stage1_ordinal: {
    top50_rbo_09_norm_mean: number | null;
    top50_signed_jaccard_mean: number | null;
    top150_signed_jaccard_mean: number | null;
    w_bar_pearson_mean: number | null;
    w_bar_spearman_mean: number | null;
    per_stratum?: Record<string, { top50_rbo_09_norm_mean?: number }>;
  };
  delta_and_des: {
    des_residual_delta_directional_recovery_mean: number | null;
    des_predicted_lfc_directional_recovery_mean: number | null;
    des_top150_directional_recovery_mean: number | null;
    residual_delta_spearman_emitted_degs_mean: number | null;
    residual_delta_pearson_emitted_degs_mean: number | null;
    residual_delta_spearman_top150_mean: number | null;
    residual_delta_pearson_top150_mean: number | null;
  };
}

export interface Gate5HardwareEntry {
  gpu_name: string | null;
  audit_passed: boolean | null;
  audit_counts: Record<string, number> | null;
  vram_model_allocated_gb: number | null;
  vram_peak_allocated_gb: number | null;
  decode_tokens_per_sec: number | null;
  batch_size: number | null;
}

export interface BenchmarksResponse {
  available: boolean;
  provenance?: {
    schema_version?: string;
    index_version?: string;
    generated_at_utc?: string;
    model_id?: string;
    model_revision?: string;
    serving_engine?: string;
    quantization_index?: string;
    concentration_um?: number;
    n_repeats_index?: number;
    research_use_only_notice?: string;
  };
  limitations?: (string | { id?: string; summary: string })[];
  benchmark1?: {
    contexts: Record<string, unknown>;
    apriori_biological_stratification: {
      target_expression_threshold?: number;
      contexts: Record<
        ContextId,
        {
          target_expression_strata?: Record<string, B1StratumEntry>;
          therapeutic_domain_strata?: Record<string, B1StratumEntry>;
          transcriptional_activity_stage2_l2_norm?: Record<string, B1StratumEntry>;
        }
      >;
    };
  };
  benchmark2?: {
    k562_aligned_positive_controls: {
      n_drugs_pool?: number;
      n_queries?: number;
      n_unique_inhibitors?: number;
      stage1_xsum_n150_tau?: {
        summary_11_axes?: LineageSummaryBlock;
        axes_11?: Record<string, unknown>[];
      };
      psmb5_cytotoxicity_guardrail_audit?: Record<string, unknown>;
    };
    lineage_misalignment_ablation: {
      n_shared_genes?: number;
      stage1_xsum_n150_tau: LineagePairBlock;
      stage2_xsum_n150_tau?: LineagePairBlock;
    };
    external_comparison_sigcom_lincs: {
      coverage_ledger?: Record<string, Record<string, unknown>>;
      operational_latency_comparison?: {
        phenocel_local_cpu_offline?: {
          warm_cached_ms?: { p50?: number; mean?: number };
          cold_first_pass_ms?: { p50?: number };
        };
        sigcom_lincs_remote_http?: {
          practical_limit_25_per_tail_50_total?: {
            wall_http_ms?: { p50?: number; mean?: number };
            server_query_time_ms?: { p50?: number };
          };
        };
      };
      shared_drug_universe_summary?: Record<string, LineageSummaryBlock | null>;
      head_to_head: {
        axis_level_wins_vs_top150?: {
          phenocel_wins: number;
          lincs_wins: number;
          ties: number;
        };
        axis_level_wins_vs_top250?: {
          phenocel_wins: number;
          lincs_wins: number;
          ties: number;
        };
        per_axis_11: LincsAxisRow[];
      };
    };
  };
  benchmark4_mode_b?: {
    fairness_contract?: Record<string, string>;
    cytotoxicity_audit_disclosure?: string;
    macro_summaries: Record<
      "all_7_cohorts" | "myeloid_leukemias_2" | "solid_tumors_5",
      {
        cohorts?: string[];
        shared_drug_universe?: {
          approved?: Record<string, ModeBMethodMetrics>;
          phase3_plus?: Record<string, ModeBMethodMetrics>;
        };
        native_catalog?: {
          approved?: Record<string, ModeBMethodMetrics>;
          phase3_plus?: Record<string, ModeBMethodMetrics>;
        };
        top25_cytotoxicity_audit?: Record<string, ModeBToxAuditEntry>;
      }
    >;
    per_cohort: Record<
      string,
      {
        cohort_id: string;
        disease_name: string | null;
        context_id: ContextId;
        lineage_group: string | null;
        creeds_id: string | null;
        geo_id: string | null;
        mondo_id: string | null;
        n_ctrl: number | null;
        n_pert: number | null;
        coverage_ratio: number | null;
        ground_truth_counts?: Record<string, number>;
        shared_drug_universe?: {
          approved?: Record<string, ModeBMethodMetrics>;
          phase3_plus?: Record<string, ModeBMethodMetrics>;
        };
        native_catalog?: {
          approved?: Record<string, ModeBMethodMetrics>;
          phase3_plus?: Record<string, ModeBMethodMetrics>;
        };
        top25_cytotoxicity_audit?: Record<string, ModeBToxAuditEntry>;
      }
    >;
  };
  benchmark3_gate5?: {
    provenance: {
      model_id?: string;
      model_revision?: string;
      n_perturbations?: number;
      n_repeats?: number;
      max_new_tokens?: number;
      bnb_skip_modules?: string[];
      stratum_counts?: Record<string, number>;
      metric_contract_note?: string;
    };
    configs: Record<"bf16_ceiling" | "int8" | "nf4", Gate5ConfigEntry>;
    hardware: Record<"bf16" | "int8" | "nf4", Gate5HardwareEntry>;
    greedy_128tok_probe?: Record<string, unknown>;
    gate5_decision?: Record<string, unknown>;
  };
  cohorts_presets: CohortPresetMeta[];
  attribution_and_licenses?: Record<string, unknown>;
  research_use_only_notice?: string;
}

export type ActiveQueryDescriptor =
  | {
      kind: "mode_a";
      label: string;
      subtitle: string;
      context_id: ContextId;
      gene_symbol?: string;
      perturbation_id?: string;
      direction: Direction;
    }
  | {
      kind: "mode_b";
      label: string;
      subtitle: string;
      context_id: ContextId;
      cohort_id?: string;
      up_genes?: string[];
      down_genes?: string[];
      lfc_map?: Record<string, number>;
      direction: Direction;
      include_cross_lineage_check: boolean;
    }
  | {
      kind: "mode_c";
      label: string;
      subtitle: string;
      context_id: ContextId;
      target_genes: string[];
      direction: TargetDirection;
      min_specificity: number | null;
    };
