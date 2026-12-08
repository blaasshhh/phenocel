import React, { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  X,
  Copy,
  Check,
  ExternalLink,
  Download,
  Orbit,
} from "lucide-react";
import type {
  ActiveQueryDescriptor,
  CandidateDiagnostic,
  ExplainResponse,
  MatchResult,
  ScreeningResponse,
  ThemeMode,
} from "../types/api";
import { MoleculeViewer } from "./MoleculeViewer";
import { buildStringDbUrl, postExportHtml } from "../lib/api";
import {
  buildCliSnippet,
  buildMcpConfigSnippet,
  buildPythonSnippet,
  formatNumber,
  SPRING_CRISP,
} from "../lib/presets";

interface CandidateDossierProps {
  open: boolean;
  onClose: () => void;
  candidate: MatchResult | null;
  diagnostic: CandidateDiagnostic | null;
  screening: ScreeningResponse | null;
  activeQuery: ActiveQueryDescriptor;
  safeOnly: boolean;
  maxPromiscuity: number | null;
  theme: ThemeMode;
  explainData: ExplainResponse | null;
  explainLoading: boolean;
  explainError: string | null;
  onRequestExplain: () => void;
  onOpenConstellation: () => void;
  constellationLoading: boolean;
}

type CodeTab = "cli" | "python" | "mcp";

export const CandidateDossier: React.FC<CandidateDossierProps> = ({
  open,
  onClose,
  candidate,
  diagnostic,
  screening,
  activeQuery,
  safeOnly,
  maxPromiscuity,
  theme,
  explainData,
  explainLoading,
  explainError,
  onRequestExplain,
  onOpenConstellation,
  constellationLoading,
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [codeTab, setCodeTab] = useState<CodeTab>("cli");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  const copyText = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1800);
    });
  };

  const smiles =
    diagnostic?.smiles_canonical ??
    (typeof explainData?.explanation.broad_hub_metadata?.smiles_canonical === "string"
      ? (explainData.explanation.broad_hub_metadata.smiles_canonical as string)
      : null);

  const inchikey =
    diagnostic?.inchikey ??
    (typeof explainData?.explanation.broad_hub_metadata?.inchikey === "string"
      ? (explainData.explanation.broad_hub_metadata.inchikey as string)
      : null);

  const leadingUp =
    explainData?.explanation.leading_edge_up ?? candidate?.matched_genes_up ?? [];
  const leadingDown =
    explainData?.explanation.leading_edge_down ?? candidate?.matched_genes_down ?? [];
  const aggUp =
    explainData?.explanation.aggravated_genes_up ?? diagnostic?.aggravated_genes_up ?? [];
  const aggDown =
    explainData?.explanation.aggravated_genes_down ??
    diagnostic?.aggravated_genes_down ??
    [];
  const stressGenes = candidate?.toxicity_alert.stress_genes_triggered ?? [];

  const stringDbUrl = useMemo(() => {
    if (explainData?.stringdb_url) return explainData.stringdb_url;
    return buildStringDbUrl([...leadingUp, ...leadingDown]);
  }, [explainData?.stringdb_url, leadingDown, leadingUp]);

  const codeSnippet = useMemo(() => {
    if (codeTab === "cli") {
      return buildCliSnippet(activeQuery, safeOnly, maxPromiscuity);
    }
    if (codeTab === "python") {
      return buildPythonSnippet(activeQuery, candidate, safeOnly);
    }
    return buildMcpConfigSnippet(activeQuery, candidate);
  }, [activeQuery, candidate, codeTab, maxPromiscuity, safeOnly]);

  const handleDownloadHtml = async () => {
    if (!screening || !candidate) return;
    setExporting(true);
    setExportError(null);
    try {
      const safeStem = `${activeQuery.label}_${candidate.name}`
        .replace(/[^A-Za-z0-9._-]+/g, "_")
        .slice(0, 64);
      const blob = await postExportHtml({
        payload: screening,
        title: `PhenoCel Report · ${activeQuery.label} (${candidate.name})`,
        explanation: explainData?.explanation ?? null,
        filename: `${safeStem}.html`,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${safeStem}.html`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "HTML export failed.");
    } finally {
      setExporting(false);
    }
  };

  // Format raw pipe-separated Broad Hub MoA strings cleanly
  const formattedMoa = candidate?.moa
    ? candidate.moa
        .split("|")
        .map((s) => s.trim())
        .filter(Boolean)
        .join(" · ")
    : "Unannotated mechanism of action";

  // Divergent gene chart counts
  const nConcordant = leadingUp.length + leadingDown.length;
  const nAggravated = aggUp.length + aggDown.length;
  const nStress = stressGenes.length;
  const maxBarCount = Math.max(1, nConcordant, nAggravated, nStress);

  const severityColor =
    candidate?.toxicity_alert.severity === "high"
      ? "var(--accent-danger)"
      : candidate?.toxicity_alert.severity === "moderate"
        ? "var(--accent-warn)"
        : "var(--accent-bio)";

  // Dynamic editorial section numbering (keeps sequence tight across modes)
  const hasChemistry = candidate?.modality === "small_molecule";
  const hasModeCDetails = Boolean(diagnostic && diagnostic.target_details.length > 0);
  const hasPathways = activeQuery.kind !== "mode_c";
  let secNum = 0;
  const nextSec = () => String(++secNum).padStart(2, "0");
  const modeCSec = hasModeCDetails ? nextSec() : null;
  const chemSec = hasChemistry ? nextSec() : null;
  const leadingSec = nextSec();
  const pathwaysSec = hasPathways ? nextSec() : null;
  const safetySec = nextSec();
  const provenanceSec = nextSec();
  const reproduceSec = nextSec();

  return (
    <AnimatePresence>
      {open && candidate && (
        <motion.div
          initial={{ x: "100%" }}
          animate={{ x: 0 }}
          exit={{ x: "100%" }}
          transition={SPRING_CRISP}
          className="fixed top-12 right-0 bottom-0 z-40 flex w-full max-w-[520px] flex-col border-l"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border-strong)",
            boxShadow: "var(--shadow-editorial)",
          }}
          role="dialog"
          aria-label={`Monograph dossier for ${candidate.name}`}
        >
          {/* Sticky Editorial Header */}
          <div
            className="flex shrink-0 items-start justify-between gap-3 border-b px-6 py-4"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className="inline-block h-[2px] w-5"
                  style={{ backgroundColor: "var(--accent-bio)" }}
                />
                <span
                  className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  Monograph Dossier · {candidate.context_id}
                </span>
                {candidate.clinical_phase && (
                  <span
                    className="font-mono-tabular rounded-[3px] border px-1.5 py-0.5 text-[9px] uppercase tracking-wider"
                    style={{
                      borderColor: "var(--border)",
                      backgroundColor: "var(--bg)",
                      color: "var(--ink-muted)",
                    }}
                  >
                    {candidate.clinical_phase}
                  </span>
                )}
              </div>
              <h2 className="font-serif-editorial m-0 mt-1.5 truncate text-[32px] leading-[1.06]">
                {candidate.name}
              </h2>
              <p
                className="m-0 mt-1 text-[11.5px] leading-snug"
                style={{ color: "var(--ink-muted)" }}
              >
                {formattedMoa}
              </p>
              {candidate.known_targets.length > 0 && (
                <p
                  className="font-mono-tabular m-0 mt-1 text-[10px]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  TARGETS: {candidate.known_targets.slice(0, 6).join(", ")}
                </p>
              )}
            </div>
            <button
              type="button"
              onClick={onClose}
              className="cursor-pointer rounded p-1.5 transition-colors hover:bg-[var(--surface-muted)]"
              aria-label="Close dossier"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          {/* Scrollable Open Monograph Body (Zero Nested Gray Cards) */}
          <div className="editorial-scroll flex-1 overflow-y-auto px-6 py-5">
            {/* Primary Metrics Ledger (Open Hairline Strip) */}
            <div
              className="grid grid-cols-4 border-y py-3"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="border-r pr-2.5" style={{ borderColor: "var(--border)" }}>
                <div
                  className="font-mono-tabular text-[9px] tracking-wider"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  <span className="normal-case">τ</span>-SCORE
                </div>
                <div className="font-mono-tabular mt-0.5 text-[17px] font-medium tracking-tight text-[var(--ink)]">
                  {candidate.tau_score > 0
                    ? `+${candidate.tau_score.toFixed(1)}`
                    : candidate.tau_score.toFixed(1)}
                </div>
              </div>

              <div className="border-r px-2.5" style={{ borderColor: "var(--border)" }}>
                <div
                  className="font-mono-tabular text-[9px] uppercase tracking-wider"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  Szalai Z
                </div>
                <div
                  className="font-mono-tabular mt-0.5 text-[17px] font-medium tracking-tight"
                  style={{ color: severityColor }}
                >
                  {formatNumber(candidate.viability_stress_score, 2)}
                </div>
              </div>

              <div className="border-r px-2.5" style={{ borderColor: "var(--border)" }}>
                <div
                  className="font-mono-tabular text-[9px] uppercase tracking-wider"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  Promisc.
                </div>
                <div
                  className="font-mono-tabular mt-0.5 text-[17px] font-medium tracking-tight"
                  style={{
                    color:
                      candidate.promiscuity_score >= 0.15
                        ? "var(--accent-warn)"
                        : "var(--ink)",
                  }}
                >
                  {formatNumber(candidate.promiscuity_score, 3)}
                </div>
              </div>

              <div className="pl-2.5">
                <div
                  className="font-mono-tabular text-[9px] tracking-wider"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {candidate.target_specificity_score !== null ? (
                    "SPECIF."
                  ) : (
                    <>
                      STAGE2 <span className="normal-case">ρ</span>
                    </>
                  )}
                </div>
                <div className="font-mono-tabular mt-0.5 text-[17px] font-medium tracking-tight text-[var(--ink)]">
                  {candidate.target_specificity_score !== null
                    ? formatNumber(candidate.target_specificity_score, 2)
                    : formatNumber(candidate.stage2_spearman, 2)}
                </div>
              </div>
            </div>

            {/* Dual-Space Readout + PLATE 02 Action */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2.5">
              <div
                className="font-mono-tabular flex flex-wrap gap-x-3 gap-y-0.5 text-[10px]"
                style={{ color: "var(--ink-muted)" }}
              >
                <span>
                  S1 XSum <strong className="font-medium text-[var(--ink)]">{formatNumber(candidate.stage1_xsum, 3)}</strong>
                </span>
                <span>
                  S1 XCos <strong className="font-medium text-[var(--ink)]">{formatNumber(candidate.stage1_xcos, 3)}</strong>
                </span>
                <span>
                  S2 XSum <strong className="font-medium text-[var(--ink)]">{formatNumber(candidate.stage2_xsum, 2)}</strong>
                </span>
              </div>

              {activeQuery.kind !== "mode_c" && (
                <button
                  type="button"
                  disabled={constellationLoading}
                  onClick={onOpenConstellation}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-[3px] px-2.5 py-1.5 text-[10.5px] font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
                  style={{
                    backgroundColor: "var(--accent-bio)",
                    color: theme === "obsidian" ? "#0A0A0B" : "#FFFFFF",
                  }}
                >
                  <Orbit className="h-3.5 w-3.5" />
                  <span>
                    {constellationLoading
                      ? "Building PLATE 02…"
                      : "3D Constellation · PLATE 02"}
                  </span>
                </button>
              )}
            </div>

            {/* Mode C Target Details if present */}
            {hasModeCDetails && diagnostic && (
              <section
                className="mt-6 border-t pt-5"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="mb-3 flex items-center gap-2">
                  <span
                    className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    {modeCSec} · Mode C Target Modulation
                  </span>
                </div>
                <div className="divide-y" style={{ borderColor: "var(--border)" }}>
                  {diagnostic.target_details.map((td, idx) => (
                    <div
                      key={td.gene}
                      className={`font-mono-tabular flex items-baseline justify-between gap-2 text-[11px] ${
                        idx === 0 ? "pb-2" : "py-2"
                      }`}
                      style={{ borderColor: "var(--border)" }}
                    >
                      <span className="font-medium text-[var(--ink)]">
                        {td.gene}{" "}
                        <span style={{ color: "var(--accent-bio)" }}>
                          {td.desired_sign === 1 ? "↑ up" : "↓ down"}
                        </span>
                      </span>
                      <span className="flex items-center gap-3 text-[10.5px]">
                        <span>
                          Stage 2 LFC{" "}
                          <strong className="font-medium text-[var(--ink)]">
                            {formatNumber(td.stage2_lfc, 3)}
                          </strong>
                        </span>
                        <span style={{ color: "var(--ink-subtle)" }}>
                          S1 w={formatNumber(td.stage1_weight, 3)}
                        </span>
                      </span>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Chemical Structure & Identifiers (2D offline SmilesDrawer <-> 3D PubChem/3Dmol) */}
            {hasChemistry && (
              <section
                className="mt-6 border-t pt-5"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="mb-3 flex items-center justify-between gap-2">
                  <span
                    className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    {chemSec} · Chemical Structure &amp; Identifiers
                  </span>
                </div>

                <MoleculeViewer
                  smiles={smiles}
                  inchikey={inchikey}
                  compoundName={candidate.name}
                  theme={theme}
                />

                {(inchikey || smiles) && (
                  <dl
                    className="m-0 mt-3 divide-y border-y text-[10.5px]"
                    style={{ borderColor: "var(--border)" }}
                  >
                    {inchikey && (
                      <div
                        className="flex items-center justify-between gap-3 py-2"
                        style={{ borderColor: "var(--border)" }}
                      >
                        <div className="flex min-w-0 items-baseline gap-3">
                          <dt
                            className="font-mono-tabular w-14 shrink-0 text-[9.5px] uppercase tracking-wider"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            InChIKey
                          </dt>
                          <dd className="font-mono-tabular m-0 truncate text-[var(--ink)]">
                            {inchikey}
                          </dd>
                        </div>
                        <button
                          type="button"
                          onClick={() => copyText("inchikey", inchikey)}
                          className="shrink-0 cursor-pointer rounded p-1 transition-colors hover:bg-[var(--surface-muted)]"
                          aria-label="Copy InChIKey"
                        >
                          {copiedKey === "inchikey" ? (
                            <Check className="h-3 w-3" style={{ color: "var(--accent-bio)" }} />
                          ) : (
                            <Copy className="h-3 w-3" style={{ color: "var(--ink-muted)" }} />
                          )}
                        </button>
                      </div>
                    )}
                    {smiles && (
                      <div
                        className="flex items-center justify-between gap-3 py-2"
                        style={{ borderColor: "var(--border)" }}
                      >
                        <div className="flex min-w-0 items-baseline gap-3">
                          <dt
                            className="font-mono-tabular w-14 shrink-0 text-[9.5px] uppercase tracking-wider"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            SMILES
                          </dt>
                          <dd
                            className="font-mono-tabular m-0 truncate"
                            style={{ color: "var(--ink-muted)" }}
                          >
                            {smiles}
                          </dd>
                        </div>
                        <button
                          type="button"
                          onClick={() => copyText("smiles", smiles)}
                          className="shrink-0 cursor-pointer rounded p-1 transition-colors hover:bg-[var(--surface-muted)]"
                          aria-label="Copy canonical SMILES"
                        >
                          {copiedKey === "smiles" ? (
                            <Check className="h-3 w-3" style={{ color: "var(--accent-bio)" }} />
                          ) : (
                            <Copy className="h-3 w-3" style={{ color: "var(--ink-muted)" }} />
                          )}
                        </button>
                      </div>
                    )}
                  </dl>
                )}
              </section>
            )}

            {/* Leading-Edge & Stress Breakdown */}
            <section
              className="mt-6 border-t pt-5"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="flex items-baseline justify-between gap-2">
                <h3
                  className="font-mono-tabular m-0 text-[9.5px] font-normal uppercase tracking-[0.14em]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {leadingSec} · Leading-Edge &amp; Stress Breakdown
                </h3>
                {leadingUp.length + leadingDown.length > 0 && (
                  <a
                    href={stringDbUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-mono-tabular inline-flex items-center gap-1 text-[10px] hover:underline"
                    style={{ color: "var(--accent-bio)" }}
                  >
                    <span>STRING-db (Top 20)</span>
                    <ExternalLink className="h-2.5 w-2.5" />
                  </a>
                )}
              </div>

              {/* Razor-Thin Editorial Proportional Bars */}
              <div className="mt-3.5 space-y-2.5 text-[10.5px]">
                <div>
                  <div className="mb-1 flex items-baseline justify-between">
                    <span style={{ color: "var(--ink-muted)" }}>
                      Concordant / Rescued{" "}
                      <span className="font-mono-tabular text-[9.5px]" style={{ color: "var(--ink-subtle)" }}>
                        ({leadingUp.length}↑ · {leadingDown.length}↓)
                      </span>
                    </span>
                    <span className="font-mono-tabular font-medium text-[var(--ink)]">
                      {nConcordant}
                    </span>
                  </div>
                  <div
                    className="h-[3px] w-full overflow-hidden rounded-full"
                    style={{ backgroundColor: "var(--surface-muted)" }}
                  >
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${(nConcordant / maxBarCount) * 100}%`,
                        backgroundColor: "var(--accent-bio)",
                      }}
                    />
                  </div>
                </div>

                {(nAggravated > 0 || activeQuery.kind === "mode_b") && (
                  <div>
                    <div className="mb-1 flex items-baseline justify-between">
                      <span style={{ color: "var(--ink-muted)" }}>
                        Aggravated{" "}
                        <span className="font-mono-tabular text-[9.5px]" style={{ color: "var(--ink-subtle)" }}>
                          ({aggUp.length}↑ · {aggDown.length}↓)
                        </span>
                      </span>
                      <span className="font-mono-tabular font-medium text-[var(--ink)]">
                        {nAggravated}
                      </span>
                    </div>
                    <div
                      className="h-[3px] w-full overflow-hidden rounded-full"
                      style={{ backgroundColor: "var(--surface-muted)" }}
                    >
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${(nAggravated / maxBarCount) * 100}%`,
                          backgroundColor: "var(--accent-warn)",
                        }}
                      />
                    </div>
                  </div>
                )}

                <div>
                  <div className="mb-1 flex items-baseline justify-between">
                    <span style={{ color: "var(--ink-muted)" }}>
                      Szalai Stress Genes Triggered
                    </span>
                    <span className="font-mono-tabular font-medium text-[var(--ink)]">
                      {nStress}
                    </span>
                  </div>
                  <div
                    className="h-[3px] w-full overflow-hidden rounded-full"
                    style={{ backgroundColor: "var(--surface-muted)" }}
                  >
                    <div
                      className="h-full rounded-full"
                      style={{
                        width: `${(nStress / maxBarCount) * 100}%`,
                        backgroundColor: "var(--accent-danger)",
                      }}
                    />
                  </div>
                </div>
              </div>

              {/* Compact Hairline Gene Tokens */}
              {leadingUp.length > 0 && (
                <div className="mt-4">
                  <div
                    className="font-mono-tabular mb-1.5 text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Matched Up ({leadingUp.length})
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {leadingUp.slice(0, 14).map((g) => (
                      <span
                        key={`up-${g}`}
                        className="font-mono-tabular rounded-[3px] border px-1.5 py-0.5 text-[9.5px] leading-tight"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--bg)",
                          color: "var(--accent-bio)",
                        }}
                      >
                        +{g}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {leadingDown.length > 0 && (
                <div className="mt-3">
                  <div
                    className="font-mono-tabular mb-1.5 text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Matched Down ({leadingDown.length})
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {leadingDown.slice(0, 14).map((g) => (
                      <span
                        key={`dn-${g}`}
                        className="font-mono-tabular rounded-[3px] border px-1.5 py-0.5 text-[9.5px] leading-tight"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--surface)",
                          color: "var(--ink)",
                        }}
                      >
                        -{g}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {aggUp.length + aggDown.length > 0 && (
                <div className="mt-3">
                  <div
                    className="font-mono-tabular mb-1.5 text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--accent-warn)" }}
                  >
                    Aggravated ({aggUp.length + aggDown.length})
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {[...aggUp.slice(0, 6), ...aggDown.slice(0, 6)].map((g) => (
                      <span
                        key={`agg-${g}`}
                        className="font-mono-tabular rounded-[3px] border px-1.5 py-0.5 text-[9.5px] leading-tight"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--bg)",
                          color: "var(--accent-warn)",
                        }}
                      >
                        {g}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>

            {/* On-Demand Biological Explanation (Enrichr + Europe PMC) */}
            {hasPathways && (
              <section
                className="mt-6 border-t pt-5"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3
                    className="font-mono-tabular m-0 text-[9.5px] font-normal uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    {pathwaysSec} · Pathways &amp; Literature
                  </h3>
                  <button
                    type="button"
                    disabled={explainLoading}
                    onClick={onRequestExplain}
                    className="font-mono-tabular inline-flex cursor-pointer items-center gap-1.5 rounded-[3px] border px-2.5 py-1 text-[10px] transition-colors hover:border-[var(--border-strong)] disabled:opacity-50"
                    style={{
                      backgroundColor: "var(--bg)",
                      borderColor: "var(--border-strong)",
                      color: "var(--ink)",
                    }}
                  >
                    <span
                      className="inline-block h-1.5 w-1.5 rounded-full"
                      style={{ backgroundColor: "var(--accent-bio)" }}
                    />
                    <span>
                      {explainLoading
                        ? "Querying Enrichr + Europe PMC…"
                        : explainData
                          ? "Refresh Explanation"
                          : "Explain · Enrichr + Europe PMC"}
                    </span>
                  </button>
                </div>

                {explainError && (
                  <div
                    className="mt-3 border-l-2 pl-3 text-[10.5px] leading-snug"
                    style={{
                      borderColor: "var(--accent-danger)",
                      color: "var(--accent-danger)",
                    }}
                  >
                    {explainError}
                  </div>
                )}

                {explainData && (
                  <div className="mt-3.5 space-y-4">
                    {explainData.explanation.third_party_privacy_notice && (
                      <p
                        className="m-0 border-l-2 pl-3 text-[10px] leading-relaxed"
                        style={{
                          borderColor: "var(--border-strong)",
                          color: "var(--ink-subtle)",
                        }}
                      >
                        {explainData.explanation.third_party_privacy_notice}
                      </p>
                    )}

                    {/* Pathways table */}
                    {explainData.explanation.enrichment && (
                      <div>
                        <div className="mb-1.5 flex items-baseline justify-between text-[10.5px]">
                          <span className="font-medium text-[var(--ink)]">
                            Enrichr · MSigDB Hallmark 2020
                          </span>
                          <span
                            className="font-mono-tabular text-[9.5px]"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            {explainData.explanation.enrichment.status}
                          </span>
                        </div>
                        {explainData.explanation.enrichment.terms.length > 0 ? (
                          <div
                            className="divide-y border-y text-[11px]"
                            style={{ borderColor: "var(--border)" }}
                          >
                            {explainData.explanation.enrichment.terms
                              .slice(0, 6)
                              .map((term) => (
                                <div
                                  key={term.term_name}
                                  className="flex items-baseline justify-between gap-3 py-1.5"
                                  style={{ borderColor: "var(--border)" }}
                                >
                                  <span className="truncate text-[var(--ink)]">
                                    {term.term_name}
                                  </span>
                                  <span
                                    className="font-mono-tabular shrink-0 text-[9.5px]"
                                    style={{ color: "var(--ink-muted)" }}
                                  >
                                    adj.p=
                                    {term.adjusted_p_value !== null
                                      ? term.adjusted_p_value.toExponential(1)
                                      : term.p_value.toExponential(1)}
                                  </span>
                                </div>
                              ))}
                          </div>
                        ) : (
                          <p
                            className="m-0 text-[10.5px]"
                            style={{ color: "var(--ink-muted)" }}
                          >
                            {explainData.explanation.enrichment.error_message ??
                              "No enriched pathways returned (or running in offline mode)."}
                          </p>
                        )}
                      </div>
                    )}

                    {/* Europe PMC Citations */}
                    {explainData.explanation.literature && (
                      <div>
                        <div className="mb-1.5 flex items-baseline justify-between text-[10.5px]">
                          <span className="font-medium text-[var(--ink)]">
                            Europe PMC Co-Mentions
                          </span>
                          <span
                            className="font-mono-tabular text-[9.5px]"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            {explainData.explanation.literature.status}
                          </span>
                        </div>
                        {explainData.explanation.literature.hits.length > 0 ? (
                          <div
                            className="divide-y border-y"
                            style={{ borderColor: "var(--border)" }}
                          >
                            {explainData.explanation.literature.hits
                              .slice(0, 5)
                              .map((hit) => {
                                const href =
                                  hit.source === "MED" && hit.pmid
                                    ? `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(hit.pmid)}/`
                                    : `https://europepmc.org/article/${encodeURIComponent(hit.source)}/${encodeURIComponent(hit.record_id)}`;
                                return (
                                  <a
                                    key={`${hit.source}-${hit.record_id}`}
                                    href={href}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="block py-2 text-[11px] transition-opacity hover:opacity-75"
                                    style={{ borderColor: "var(--border)" }}
                                  >
                                    <div className="line-clamp-2 font-medium text-[var(--ink)]">
                                      {hit.title}
                                    </div>
                                    <div
                                      className="font-mono-tabular mt-1 flex items-center gap-2 text-[9.5px]"
                                      style={{ color: "var(--ink-subtle)" }}
                                    >
                                      {hit.pub_year && <span>{hit.pub_year}</span>}
                                      {hit.journal_title && (
                                        <span className="truncate">{hit.journal_title}</span>
                                      )}
                                      {hit.pmid && <span>PMID:{hit.pmid}</span>}
                                    </div>
                                  </a>
                                );
                              })}
                          </div>
                        ) : (
                          <p
                            className="m-0 text-[10.5px]"
                            style={{ color: "var(--ink-muted)" }}
                          >
                            {explainData.explanation.literature.error_message ??
                              "No Europe PMC hits returned (or running offline)."}
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </section>
            )}

            {/* Safety & Szalai Viability Guardrail (Open Hairline Strip — Zero Tinted Box) */}
            <section
              className="mt-6 border-t pt-5"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="mb-3 flex items-baseline justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className="inline-block h-1.5 w-1.5 rounded-full"
                    style={{ backgroundColor: severityColor }}
                  />
                  <h3
                    className="font-mono-tabular m-0 text-[9.5px] font-normal uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    {safetySec} · Szalai Viability Guardrail
                  </h3>
                </div>
                <span
                  className="font-mono-tabular text-[11px] font-medium"
                  style={{ color: severityColor }}
                >
                  {candidate.toxicity_alert.severity.toUpperCase()} · Z ={" "}
                  {formatNumber(candidate.toxicity_alert.viability_stress_score, 2)}
                </span>
              </div>

              <div
                className="border-l-2 pl-3.5"
                style={{ borderColor: severityColor }}
              >
                <p
                  className="m-0 text-[11.5px] leading-relaxed"
                  style={{ color: "var(--ink-muted)" }}
                >
                  {candidate.toxicity_alert.advisory_note}
                </p>
                {stressGenes.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {stressGenes.slice(0, 10).map((sg) => (
                      <span
                        key={sg}
                        className="font-mono-tabular rounded-[3px] border px-1.5 py-0.5 text-[9.5px] leading-tight"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--bg)",
                          color: "var(--ink)",
                        }}
                      >
                        {sg}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* ProvenanceBlock & Research-Use-Only (Open Specification Grid) */}
            <section
              className="mt-6 border-t pt-5"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="mb-3 flex items-baseline justify-between gap-2">
                <h3
                  className="font-mono-tabular m-0 text-[9.5px] font-normal uppercase tracking-[0.14em]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {provenanceSec} · Provenance &amp; RUO Disclosure
                </h3>
                <span
                  className="font-mono-tabular inline-flex items-center gap-1.5 text-[9.5px]"
                  style={{
                    color:
                      candidate.provenance.domain_status === "in_distribution"
                        ? "var(--accent-bio)"
                        : "var(--accent-warn)",
                  }}
                >
                  <span
                    className="inline-block h-1.5 w-1.5 rounded-full"
                    style={{
                      backgroundColor:
                        candidate.provenance.domain_status === "in_distribution"
                          ? "var(--accent-bio)"
                          : "var(--accent-warn)",
                    }}
                  />
                  {candidate.provenance.domain_status}
                </span>
              </div>

              <dl
                className="m-0 grid grid-cols-2 gap-x-6 gap-y-2.5 border-y py-3"
                style={{ borderColor: "var(--border)" }}
              >
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Model
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 truncate text-[11px] text-[var(--ink)]">
                    {candidate.provenance.model_id}
                  </dd>
                </div>
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Precision
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 text-[11px] text-[var(--ink)]">
                    {candidate.provenance.quantization}
                  </dd>
                </div>
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Context
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 text-[11px] text-[var(--ink)]">
                    {candidate.provenance.context_id}
                  </dd>
                </div>
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Decoder
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 text-[11px] text-[var(--ink)]">
                    {candidate.provenance.decoder_name}
                  </dd>
                </div>
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Dose
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 text-[11px] text-[var(--ink)]">
                    {candidate.provenance.concentration_um !== null
                      ? `${candidate.provenance.concentration_um} µM`
                      : "n/a"}
                  </dd>
                </div>
                <div>
                  <dt
                    className="font-mono-tabular text-[9px] uppercase tracking-wider"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Repeats
                  </dt>
                  <dd className="font-mono-tabular m-0 mt-0.5 text-[11px] text-[var(--ink)]">
                    n={candidate.provenance.n_repeats}
                  </dd>
                </div>
              </dl>

              <div
                className="mt-3.5 border-l-2 pl-3.5"
                style={{ borderColor: "var(--accent-warn)" }}
              >
                <div
                  className="font-mono-tabular text-[9px] uppercase tracking-[0.14em]"
                  style={{ color: "var(--ink)" }}
                >
                  Research-Use-Only · ~49% Signal Ceiling
                </div>
                <p
                  className="m-0 mt-1 text-[10.5px] leading-relaxed"
                  style={{ color: "var(--ink-muted)" }}
                >
                  {candidate.provenance.research_use_only_notice} Verify across
                  multiple cell lineages (~49% CellGemma biological signal
                  ceiling).
                </p>
              </div>
            </section>

            {/* Adoption Bridge: Reproduce & Compose (Clean Toolbar — Zero Overlapping Copy Button) */}
            <section
              className="mt-6 border-t pt-5 pb-3"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3
                  className="font-mono-tabular m-0 text-[9.5px] font-normal uppercase tracking-[0.14em]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {reproduceSec} · Reproduce &amp; Compose
                </h3>
                <button
                  type="button"
                  onClick={() => copyText("snippet", codeSnippet)}
                  className="font-mono-tabular inline-flex cursor-pointer items-center gap-1 text-[10px] transition-colors hover:text-[var(--ink)]"
                  style={{
                    color:
                      copiedKey === "snippet"
                        ? "var(--accent-bio)"
                        : "var(--ink-muted)",
                  }}
                >
                  {copiedKey === "snippet" ? (
                    <>
                      <Check className="h-3 w-3" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      <span>Copy snippet</span>
                    </>
                  )}
                </button>
              </div>

              {/* Clean Underline Tab Bar */}
              <div
                className="mt-2.5 flex items-center gap-4 border-b"
                style={{ borderColor: "var(--border)" }}
              >
                {(["cli", "python", "mcp"] as const).map((t) => {
                  const active = codeTab === t;
                  return (
                    <button
                      key={t}
                      type="button"
                      onClick={() => setCodeTab(t)}
                      className="font-mono-tabular relative cursor-pointer pb-2 text-[10px] uppercase tracking-wider transition-colors"
                      style={{
                        color: active ? "var(--ink)" : "var(--ink-subtle)",
                        fontWeight: active ? 500 : 400,
                      }}
                    >
                      {t === "mcp" ? "MCP + BioMCP" : t}
                      {active && (
                        <span
                          className="absolute right-0 bottom-[-1px] left-0 h-[1.5px]"
                          style={{ backgroundColor: "var(--ink)" }}
                        />
                      )}
                    </button>
                  );
                })}
              </div>

              <pre
                className="font-mono-tabular editorial-scroll m-0 mt-3 max-h-48 overflow-auto rounded-[3px] border p-3 text-[10px] leading-relaxed"
                style={{
                  borderColor: "var(--border)",
                  backgroundColor: "var(--bg)",
                  color: "var(--ink)",
                }}
              >
                {codeSnippet}
              </pre>

              <div className="mt-3.5">
                <button
                  type="button"
                  disabled={exporting || !screening}
                  onClick={handleDownloadHtml}
                  className="flex w-full cursor-pointer items-center justify-center gap-2 rounded-[3px] px-3.5 py-2.5 text-[11.5px] font-medium transition-opacity hover:opacity-90 disabled:opacity-50"
                  style={{
                    backgroundColor: "var(--ink)",
                    color: "var(--bg)",
                  }}
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>
                    {exporting
                      ? "Rendering Standalone HTML Report…"
                      : "Download Standalone HTML Report"}
                  </span>
                </button>
              </div>
              {exportError && (
                <p
                  className="mt-2 mb-0 border-l-2 pl-2.5 text-[10.5px]"
                  style={{
                    borderColor: "var(--accent-danger)",
                    color: "var(--accent-danger)",
                  }}
                >
                  {exportError}
                </p>
              )}
            </section>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
