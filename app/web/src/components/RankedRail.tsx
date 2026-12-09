import React from "react";
import { motion } from "motion/react";
import {
  ArrowUp,
  ArrowDown,
  Filter,
  GitCompare,
  X,
} from "lucide-react";
import type {
  ActiveQueryDescriptor,
  CrossLineageSummary,
  ScreeningResponse,
} from "../types/api";
import { formatNumber, formatPct, SPRING_CRISP } from "../lib/presets";

interface RankedRailProps {
  activeQuery: ActiveQueryDescriptor;
  screening: ScreeningResponse | null;
  baselineRanks: Map<string, number>;
  crossLineage: CrossLineageSummary | null;
  selectedId: string | null;
  onSelectCandidate: (perturbationId: string) => void;
  clinicalPhaseFilter: string;
  onClinicalPhaseChange: (phase: string) => void;
  maxPromiscuity: number | null;
  onMaxPromiscuityChange: (val: number | null) => void;
  safeOnly: boolean;
  loading: boolean;
  error: string | null;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}

export const RankedRail: React.FC<RankedRailProps> = ({
  activeQuery,
  screening,
  baselineRanks,
  crossLineage,
  selectedId,
  onSelectCandidate,
  clinicalPhaseFilter,
  onClinicalPhaseChange,
  maxPromiscuity,
  onMaxPromiscuityChange,
  safeOnly,
  loading,
  error,
  mobileOpen = false,
  onCloseMobile,
}) => {
  const results = screening?.results ?? [];
  const diagnostics = screening?.diagnostics ?? null;
  const basalSummaries = screening?.target_basal_summaries ?? [];
  const isModeB = activeQuery.kind === "mode_b";
  const isModeC = activeQuery.kind === "mode_c";

  const blockedDownSummaries = basalSummaries.filter(
    (s) => s.desired_direction === "down" && s.n_negative_lfc_rows === 0,
  );
  const blockedUpSummaries = basalSummaries.filter(
    (s) => s.desired_direction === "up" && s.n_positive_lfc_rows === 0,
  );
  const softClampBlocked =
    blockedDownSummaries.length > 0 || blockedUpSummaries.length > 0;
  const hasBlockedDown = blockedDownSummaries.length > 0;
  const hasBlockedUp = blockedUpSummaries.length > 0;

  const lowBasalSummaries = basalSummaries.filter(
    (s) =>
      !softClampBlocked &&
      ((s.basal_mean_expr !== null && s.basal_mean_expr < 0.1) ||
        Boolean(s.warning) ||
        (s.desired_direction === "up" &&
          s.n_negative_lfc_rows === 0 &&
          s.n_catalog_rows_checked > 0)),
  );

  const maxAbsTau = Math.max(
    1,
    ...results.map((r) => Math.abs(r.tau_score)),
  );

  const content = (
    <aside
      aria-label="Ranked Candidates"
      className="flex h-full w-full flex-col border-l"
      style={{
        backgroundColor: "var(--surface)",
        borderColor: "var(--border)",
      }}
    >
      {/* Rail Header + Inline Compact Filters */}
      <div
        className="shrink-0 border-b px-3.5 py-2.5"
        style={{ borderColor: "var(--border)" }}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="font-mono-tabular text-[10px] font-semibold uppercase tracking-widest">
              Ranked Index
            </span>
            {diagnostics && (
              <span
                className="font-mono-tabular text-[10px]"
                style={{ color: "var(--ink-subtle)" }}
              >
                {results.length} / {diagnostics.n_candidates_eligible.toLocaleString()}
              </span>
            )}
          </div>
          {onCloseMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              className="rounded p-1 hover:bg-[var(--surface-muted)] lg:hidden"
              aria-label="Close ranked list"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        {/* Discreet inline filters */}
        <div className="mt-2 flex items-center gap-1.5 text-[11px]">
          <Filter
            className="h-3 w-3 shrink-0"
            style={{ color: "var(--ink-subtle)" }}
          />
          <select
            aria-label="Filter by clinical phase"
            value={clinicalPhaseFilter}
            onChange={(e) => onClinicalPhaseChange(e.target.value)}
            className="h-6 flex-1 rounded px-1.5 text-[11px]"
            style={{
              backgroundColor: "var(--bg)",
              border: "1px solid var(--border)",
              color: "var(--ink)",
            }}
          >
            <option value="all">Phase: All</option>
            <option value="Launched">Launched</option>
            <option value="Phase 3">Phase 3</option>
            <option value="Launched+Phase 3">Launched + Ph3</option>
          </select>

          <select
            aria-label="Filter by max promiscuity"
            value={maxPromiscuity === null ? "any" : String(maxPromiscuity)}
            onChange={(e) =>
              onMaxPromiscuityChange(
                e.target.value === "any" ? null : Number(e.target.value),
              )
            }
            className="font-mono-tabular h-6 flex-1 rounded px-1.5 text-[11px]"
            style={{
              backgroundColor: "var(--bg)",
              border: "1px solid var(--border)",
              color: "var(--ink)",
            }}
          >
            <option value="any">Promisc: Any</option>
            <option value="0.15">Promisc ≤ 0.15</option>
            <option value="0.10">Promisc ≤ 0.10</option>
          </select>
        </div>

        {/* Mode Diagnostics Strip */}
        {isModeB && diagnostics && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5 text-[10.5px]">
            <span
              className="font-mono-tabular rounded px-1.5 py-0.5"
              style={{
                backgroundColor: "var(--surface-muted)",
                color: "var(--ink-muted)",
              }}
            >
              Coverage {formatPct(diagnostics.query_coverage, 0)} (
              {diagnostics.n_query_genes_matched}/{diagnostics.n_query_genes_input})
            </span>
            {diagnostics.undersized_signature && (
              <span
                className="font-mono-tabular rounded px-1.5 py-0.5"
                style={{
                  backgroundColor: "var(--accent-warn-soft)",
                  color: "var(--accent-warn)",
                }}
                title={diagnostics.undersized_warning ?? "Undersized signature (<150 per tail)"}
              >
                Short sig
              </span>
            )}
            {crossLineage && crossLineage.available && (
              <span
                className="font-mono-tabular inline-flex items-center gap-1 rounded px-1.5 py-0.5"
                style={{
                  backgroundColor: "var(--accent-bio-soft)",
                  color: "var(--accent-bio)",
                }}
                title={`Cross-lineage overlap with ${crossLineage.sibling_context_id} top-10 reversers`}
              >
                <GitCompare className="h-3 w-3" />
                <span>
                  {crossLineage.sibling_context_id}: {crossLineage.overlap_in_top_k} overlap
                </span>
              </span>
            )}
          </div>
        )}

        {/* Mode C Soft-Clamp Danger Strip (Open Editorial Hairline — Zero Tinted Box) */}
        {isModeC && softClampBlocked && (
          <div
            className="mt-3 border-t pt-2.5 text-[11px] leading-snug"
            style={{ borderColor: "var(--border)" }}
          >
            <div
              className="border-l-2 pl-3"
              style={{ borderColor: "var(--accent-danger)" }}
            >
              <div className="mb-1 flex items-center gap-1.5">
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: "var(--accent-danger)" }}
                />
                <span
                  className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                  style={{ color: "var(--accent-danger)" }}
                >
                  {hasBlockedDown
                    ? "Basal-Zero Soft-Clamp Block"
                    : "Stage 2 Direction Block"}
                </span>
              </div>
              {basalSummaries.map((s) => {
                const isDown = s.desired_direction === "down";
                const zeroLabel = isDown ? "n_negative_lfc_rows" : "n_positive_lfc_rows";
                const zeroCount = isDown ? s.n_negative_lfc_rows : s.n_positive_lfc_rows;
                return (
                  <div key={s.gene} className="space-y-1">
                    <p className="m-0 text-[11px]" style={{ color: "var(--ink)" }}>
                      <span className="font-mono-tabular font-medium">{s.gene}</span>{" "}
                      has{" "}
                      <span className="font-mono-tabular font-medium">
                        {zeroLabel} = {zeroCount} /{" "}
                        {s.n_catalog_rows_checked.toLocaleString()}
                      </span>{" "}
                      (LFC [{formatNumber(s.lfc_min, 3)}, {formatNumber(s.lfc_max, 3)}]).
                    </p>
                    {s.warning && (
                      <p
                        className="m-0 text-[10px] leading-relaxed"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        {s.warning}
                      </p>
                    )}
                  </div>
                );
              })}
              {screening?.provenance && (
                <div
                  className="font-mono-tabular mt-2 border-t pt-1.5 text-[9px]"
                  style={{
                    borderColor: "var(--border)",
                    color: "var(--ink-subtle)",
                  }}
                >
                  {screening.provenance.model_id} · {screening.provenance.context_id} ·{" "}
                  decoder={screening.provenance.decoder_name} ·{" "}
                  {screening.provenance.quantization} ·{" "}
                  {screening.provenance.domain_status}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Mode C Low-Basal Warning Strip (Open Editorial Hairline) */}
        {isModeC && !softClampBlocked && lowBasalSummaries.length > 0 && (
          <div
            className="mt-3 border-t pt-2.5 text-[10.5px] leading-snug"
            style={{ borderColor: "var(--border)" }}
          >
            <div
              className="border-l-2 pl-3"
              style={{ borderColor: "var(--accent-warn)" }}
            >
              <div className="mb-1 flex items-center gap-1.5">
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{ backgroundColor: "var(--accent-warn)" }}
                />
                <span
                  className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                  style={{ color: "var(--accent-warn)" }}
                >
                  Low-Basal Target Expression
                </span>
              </div>
              {lowBasalSummaries.map((s) => (
                <p
                  key={s.gene}
                  className="m-0 text-[10.5px] leading-relaxed"
                  style={{ color: "var(--ink-muted)" }}
                >
                  <span className="font-mono-tabular font-medium text-[var(--ink)]">
                    {s.gene}
                  </span>
                  : {s.n_positive_lfc_rows.toLocaleString()} positive /{" "}
                  {s.n_negative_lfc_rows.toLocaleString()} negative LFC rows (max{" "}
                  {formatNumber(s.lfc_max, 2)}).{" "}
                  {s.warning ?? "Confirm baseline antigen level in target tissue."}
                </p>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Scrollable Candidate List */}
      <div className="editorial-scroll flex-1 overflow-y-auto">
        {error ? (
          <div className="p-4">
            <div
              className="border-l-2 pl-3 text-[11px]"
              style={{ borderColor: "var(--accent-danger)" }}
            >
              <span
                className="font-mono-tabular block text-[9.5px] uppercase tracking-[0.14em]"
                style={{ color: "var(--accent-danger)" }}
              >
                Screening Error
              </span>
              <p className="mt-1 mb-0" style={{ color: "var(--ink-muted)" }}>
                {error}
              </p>
            </div>
          </div>
        ) : loading && results.length === 0 ? (
          <div className="space-y-2 p-4">
            {Array.from({ length: 8 }).map((_, idx) => (
              <div
                key={idx}
                className="h-14 animate-pulse rounded"
                style={{ backgroundColor: "var(--surface-muted)" }}
              />
            ))}
          </div>
        ) : results.length === 0 ? (
          <div
            className="p-5 text-center text-[12px]"
            style={{ color: "var(--ink-muted)" }}
          >
            <p className="m-0 font-medium text-[var(--ink)]">
              0 eligible candidates returned
            </p>
            <p className="mt-1 mb-0 text-[11px]">
              {hasBlockedDown && hasBlockedUp
                ? "Selected targets include both a basal-zero gene blocked from downregulation under the Stage 2 non-negative soft-clamp and a target with zero positive Stage 2 LFC rows in this context."
                : hasBlockedDown
                  ? "Target is biologically unexpressed at baseline in this context; downregulation is impossible under the Stage 2 non-negative soft-clamp."
                  : hasBlockedUp
                    ? "No catalog compounds produce positive Stage 2 LFC for this target in the selected context."
                    : "Adjust clinical phase, promiscuity, or toxicity filters to broaden results."}
            </p>
          </div>
        ) : (
          <div
            role="list"
            aria-label="Ranked candidate compounds"
            className="divide-y"
            style={{ borderColor: "var(--border)" }}
          >
            {results.map((item, idx) => {
              const rank = idx + 1;
              const prevRank = baselineRanks.get(item.perturbation_id);
              const rankDelta =
                prevRank !== undefined && prevRank !== rank
                  ? prevRank - rank
                  : 0;
              const isSelected = item.perturbation_id === selectedId;
              const severity = item.toxicity_alert.severity;
              const isHighPromisc = item.promiscuity_score >= 0.15;
              const barPct = Math.min(
                100,
                (Math.abs(item.tau_score) / maxAbsTau) * 100,
              );

              const dotColor =
                severity === "high"
                  ? "var(--accent-danger)"
                  : severity === "moderate"
                    ? "var(--accent-warn)"
                    : "var(--accent-bio)";

              return (
                <motion.button
                  key={item.perturbation_id}
                  layout
                  transition={SPRING_CRISP}
                  type="button"
                  onClick={() => {
                    onSelectCandidate(item.perturbation_id);
                    onCloseMobile?.();
                  }}
                  className="group relative flex w-full items-start gap-2.5 px-3.5 py-2.5 text-left transition-colors hover:bg-[var(--surface-muted)]"
                  style={{
                    backgroundColor: isSelected
                      ? "var(--surface-muted)"
                      : "transparent",
                    borderColor: "var(--border)",
                  }}
                >
                  {/* Active selection left hairline */}
                  {isSelected && (
                    <span
                      className="absolute top-0 bottom-0 left-0 w-[2px]"
                      style={{ backgroundColor: "var(--accent-bio)" }}
                    />
                  )}

                  {/* Rank column + Animated rank-delta badge */}
                  <div className="flex w-9 shrink-0 flex-col items-start pt-0.5">
                    <span
                      className="font-mono-tabular text-[11px] font-medium"
                      style={{
                        color: isSelected
                          ? "var(--accent-bio)"
                          : "var(--ink-subtle)",
                      }}
                    >
                      {String(rank).padStart(2, "0")}
                    </span>
                    {rankDelta !== 0 && (
                      <motion.span
                        initial={{ opacity: 0, y: 4 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={SPRING_CRISP}
                        className="font-mono-tabular mt-0.5 inline-flex items-center text-[9.5px] font-semibold"
                        style={{
                          color:
                            rankDelta > 0
                              ? "var(--accent-bio)"
                              : "var(--ink-subtle)",
                        }}
                        title={`Moved from #${prevRank} to #${rank} under active filters`}
                      >
                        {rankDelta > 0 ? (
                          <ArrowUp className="h-2.5 w-2.5" />
                        ) : (
                          <ArrowDown className="h-2.5 w-2.5" />
                        )}
                        {rankDelta > 0 ? `+${rankDelta}` : rankDelta}
                      </motion.span>
                    )}
                  </div>

                  {/* Center metadata */}
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate text-[12.5px] font-medium text-[var(--ink)]">
                        {item.name}
                      </span>
                      <span
                        className="inline-block h-1.5 w-1.5 shrink-0 rounded-full"
                        style={{ backgroundColor: dotColor }}
                        title={`Szalai viability stress Z=${formatNumber(item.viability_stress_score, 2)} (${severity})`}
                      />
                    </div>
                    <div
                      className="mt-0.5 truncate text-[10.5px]"
                      style={{ color: "var(--ink-muted)" }}
                    >
                      {item.moa
                        ? item.moa
                            .split("|")
                            .map((s) => s.trim())
                            .filter(Boolean)
                            .join(" · ")
                        : "Unannotated MoA"}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[9.5px]">
                      {item.clinical_phase && (
                        <span
                          className="font-mono-tabular rounded px-1 py-0.5"
                          style={{
                            backgroundColor: "var(--bg)",
                            border: "1px solid var(--border)",
                            color: "var(--ink-muted)",
                          }}
                        >
                          {item.clinical_phase}
                        </span>
                      )}
                      {severity === "high" && (
                        <span
                          className="font-mono-tabular rounded px-1 py-0.5"
                          style={{
                            backgroundColor: "var(--accent-danger-soft)",
                            color: "var(--accent-danger)",
                          }}
                        >
                          Z={formatNumber(item.viability_stress_score, 1)}
                        </span>
                      )}
                      {severity === "moderate" && (
                        <span
                          className="font-mono-tabular rounded px-1 py-0.5"
                          style={{
                            backgroundColor: "var(--accent-warn-soft)",
                            color: "var(--accent-warn)",
                          }}
                        >
                          Z={formatNumber(item.viability_stress_score, 1)}
                        </span>
                      )}
                      {isHighPromisc && (
                        <span
                          className="font-mono-tabular rounded px-1 py-0.5"
                          style={{
                            backgroundColor: "var(--accent-warn-soft)",
                            color: "var(--accent-warn)",
                          }}
                          title="High promiscuity alert (>= 0.15)"
                        >
                          promisc {formatNumber(item.promiscuity_score, 2)}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Right score + proportional micro-bar */}
                  <div className="flex w-16 shrink-0 flex-col items-end pt-0.5">
                    <span
                      className="font-mono-tabular text-[12px] font-semibold"
                      style={{
                        color:
                          severity === "high"
                            ? "var(--accent-danger)"
                            : "var(--ink)",
                      }}
                    >
                      {item.tau_score > 0 ? `+${item.tau_score.toFixed(1)}` : item.tau_score.toFixed(1)}
                    </span>
                    <span
                      className="font-mono-tabular text-[9px]"
                      style={{ color: "var(--ink-subtle)" }}
                    >
                      {isModeC && item.target_specificity_score !== null
                        ? `spec ${formatNumber(item.target_specificity_score, 2)}`
                        : "τ-score"}
                    </span>
                    <div
                      className="mt-1.5 h-[2px] w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: "var(--border)" }}
                    >
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${barPct}%`,
                          backgroundColor:
                            severity === "high"
                              ? "var(--accent-danger)"
                              : "var(--accent-bio)",
                        }}
                      />
                    </div>
                  </div>
                </motion.button>
              );
            })}
          </div>
        )}
      </div>

      {/* Footer Micro-Status */}
      <div
        className="font-mono-tabular flex shrink-0 items-center justify-between border-t px-3.5 py-1.5 text-[9.5px]"
        style={{
          borderColor: "var(--border)",
          backgroundColor: "var(--bg)",
          color: "var(--ink-subtle)",
        }}
      >
        <span>
          {safeOnly ? "Safe filter active (Z≤3.0)" : "All toxicity strata shown"}
        </span>
        <span>Click row for Dossier</span>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop persistent 360px rail */}
      <div className="hidden h-full w-[360px] shrink-0 lg:block">{content}</div>

      {/* Narrow-viewport responsive slide drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex justify-end lg:hidden">
          <div
            className="fixed inset-0 bg-black/35"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full w-[340px] max-w-[90vw]">
            {content}
          </div>
        </div>
      )}
    </>
  );
};
