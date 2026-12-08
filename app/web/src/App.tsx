import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MotionConfig } from "motion/react";
import { SlidersHorizontal } from "lucide-react";
import type {
  ActiveQueryDescriptor,
  BenchmarksResponse,
  CatalogResponse,
  ContextId,
  CrossLineageSummary,
  DecisionCube,
  DiseasePole,
  ExplainRequest,
  ExplainResponse,
  GeneConstellationNode,
  HealthResponse,
  MatchResult,
  ScreeningResponse,
  ThemeMode,
} from "./types/api";
import {
  fetchBenchmarks,
  fetchCatalog,
  fetchHealth,
  postExplain,
  postReverse,
  postSearch,
  postTarget,
} from "./lib/api";
import { QUICK_PRESETS } from "./lib/presets";
import { PaperGrainOverlay } from "./components/BrandMark";
import { TopBar, type MainTab } from "./components/TopBar";
import { SpatialCanvas, type PlateMode } from "./components/SpatialCanvas";
import { RankedRail } from "./components/RankedRail";
import { CandidateDossier } from "./components/CandidateDossier";
import { ProvenancePopover } from "./components/ProvenancePopover";
import { CommandPalette } from "./components/CommandPalette";
import { CustomQueryDrawer } from "./components/CustomQueryDrawer";
import { ZeroShotDrawer } from "./components/ZeroShotDrawer";
import { BenchmarksMonograph } from "./components/BenchmarksMonograph";

function phaseFilterToList(phase: string): string[] | null {
  if (phase === "all") return null;
  if (phase === "Launched+Phase 3") return ["Launched", "Phase 3"];
  return [phase];
}

export const App: React.FC = () => {
  const [theme, setTheme] = useState<ThemeMode>("stone");
  const [activeTab, setActiveTab] = useState<MainTab>("atlas");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [catalogs, setCatalogs] = useState<
    Partial<Record<ContextId, CatalogResponse>>
  >({});
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [benchmarksLoading, setBenchmarksLoading] = useState(false);
  const [benchmarksError, setBenchmarksError] = useState<string | null>(null);

  // Active screening state (lands directly on MTOR in k562_aligned!)
  const [activeQuery, setActiveQuery] = useState<ActiveQueryDescriptor>(
    QUICK_PRESETS[0].query,
  );
  const [safeOnly, setSafeOnly] = useState(false);
  const [clinicalPhaseFilter, setClinicalPhaseFilter] = useState("all");
  const [maxPromiscuity, setMaxPromiscuity] = useState<number | null>(null);

  const [screening, setScreening] = useState<ScreeningResponse | null>(null);
  const [queryRowIndex, setQueryRowIndex] = useState<number | null>(null);
  const [queryCoords, setQueryCoords] = useState<[number, number, number] | null>(
    null,
  );
  const [diseasePole, setDiseasePole] = useState<DiseasePole | null>(null);
  const [crossLineage, setCrossLineage] = useState<CrossLineageSummary | null>(
    null,
  );
  const [decisionCube, setDecisionCube] = useState<DecisionCube | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [screenLoading, setScreenLoading] = useState(false);
  const [screenError, setScreenError] = useState<string | null>(null);

  // Baseline unfiltered ranks per query signature (for animated rank-delta badges)
  const [baselineRanks, setBaselineRanks] = useState<Map<string, number>>(
    () => new Map(),
  );
  const lastQuerySigRef = useRef<string>("");

  // Selection, Dossier & PLATE 02 Constellation
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dossierOpen, setDossierOpen] = useState(false);
  const [explainData, setExplainData] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  const [plateMode, setPlateMode] = useState<PlateMode>("atlas");
  const [constellationCandidate, setConstellationCandidate] =
    useState<MatchResult | null>(null);
  const [constellationNodes, setConstellationNodes] = useState<
    GeneConstellationNode[]
  >([]);
  const [constellationLoading, setConstellationLoading] = useState(false);

  // Overlays & Drawers
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [customQueryOpen, setCustomQueryOpen] = useState(false);
  const [zeroShotOpen, setZeroShotOpen] = useState(false);
  const [provenanceOpen, setProvenanceOpen] = useState(false);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);

  // Sync theme to DOM attribute
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Global keyboard shortcuts (Cmd/Ctrl+K, Esc)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        if (paletteOpen) setPaletteOpen(false);
        else if (provenanceOpen) setProvenanceOpen(false);
        else if (customQueryOpen) setCustomQueryOpen(false);
        else if (zeroShotOpen) setZeroShotOpen(false);
        else if (dossierOpen) setDossierOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [customQueryOpen, dossierOpen, paletteOpen, provenanceOpen, zeroShotOpen]);

  // Initial bootstrap: health, both catalogs (k562 first), and benchmarks
  useEffect(() => {
    const ac = new AbortController();

    fetchHealth(ac.signal)
      .then((h) => setHealth(h))
      .catch(() => {});

    fetchCatalog("k562_aligned", ac.signal)
      .then((c) => setCatalogs((prev) => ({ ...prev, k562_aligned: c })))
      .catch(() => {});

    fetchCatalog("tahoe_solid", ac.signal)
      .then((c) => setCatalogs((prev) => ({ ...prev, tahoe_solid: c })))
      .catch(() => {});

    setBenchmarksLoading(true);
    fetchBenchmarks(ac.signal)
      .then((b) => {
        setBenchmarks(b);
        setBenchmarksError(null);
      })
      .catch((err) => {
        if (!ac.signal.aborted) {
          setBenchmarksError(
            err instanceof Error ? err.message : "Failed to load benchmarks.",
          );
        }
      })
      .finally(() => {
        if (!ac.signal.aborted) setBenchmarksLoading(false);
      });

    return () => ac.abort();
  }, []);

  // Ensure active catalog is fetched if missing
  useEffect(() => {
    if (catalogs[activeQuery.context_id]) return;
    const ac = new AbortController();
    fetchCatalog(activeQuery.context_id, ac.signal)
      .then((c) =>
        setCatalogs((prev) => ({ ...prev, [activeQuery.context_id]: c })),
      )
      .catch(() => {});
    return () => ac.abort();
  }, [activeQuery.context_id, catalogs]);

  // Execute active screening query whenever query or filters change
  useEffect(() => {
    const ac = new AbortController();
    const querySig = JSON.stringify(activeQuery);
    const queryChanged = querySig !== lastQuerySigRef.current;

    if (queryChanged) {
      lastQuerySigRef.current = querySig;
      setBaselineRanks(new Map());
      setSelectedId(null);
      setDossierOpen(false);
      setExplainData(null);
      setExplainError(null);
      setPlateMode("atlas");
      setConstellationCandidate(null);
      setConstellationNodes([]);
    }

    setScreenLoading(true);
    setScreenError(null);

    const phases = phaseFilterToList(clinicalPhaseFilter);
    const isUnfiltered =
      !safeOnly && clinicalPhaseFilter === "all" && maxPromiscuity === null;

    const run = async () => {
      try {
        if (activeQuery.kind === "mode_a") {
          const resp = await postSearch(
            {
              context_id: activeQuery.context_id,
              gene_symbol: activeQuery.gene_symbol ?? null,
              perturbation_id: activeQuery.perturbation_id ?? null,
              direction: activeQuery.direction,
              top_k: 40,
              exclude_high_toxicity: safeOnly,
              clinical_phases: phases,
              max_promiscuity: maxPromiscuity,
            },
            ac.signal,
          );
          if (ac.signal.aborted) return;
          setScreening(resp.screening);
          setQueryRowIndex(resp.query_row_index);
          setQueryCoords(resp.query_coords);
          setDiseasePole(null);
          setCrossLineage(null);
          setDecisionCube(null);
          setElapsedMs(resp.elapsed_ms);

          if (isUnfiltered || queryChanged) {
            const map = new Map<string, number>();
            resp.screening.results.forEach((r, idx) =>
              map.set(r.perturbation_id, idx + 1),
            );
            if (isUnfiltered) setBaselineRanks(map);
          }
        } else if (activeQuery.kind === "mode_b") {
          const resp = await postReverse(
            {
              context_id: activeQuery.context_id,
              cohort_id: activeQuery.cohort_id ?? null,
              up_genes: activeQuery.cohort_id ? null : activeQuery.up_genes ?? null,
              down_genes: activeQuery.cohort_id ? null : activeQuery.down_genes ?? null,
              lfc_map: activeQuery.cohort_id ? null : activeQuery.lfc_map ?? null,
              direction: activeQuery.direction,
              top_k: 40,
              exclude_high_toxicity: safeOnly,
              clinical_phases: phases,
              max_promiscuity: maxPromiscuity,
              include_cross_lineage_check: activeQuery.include_cross_lineage_check,
            },
            ac.signal,
          );
          if (ac.signal.aborted) return;
          setScreening(resp.screening);
          setQueryRowIndex(null);
          setQueryCoords(null);
          setDiseasePole(resp.disease_pole);
          setCrossLineage(resp.cross_lineage_summary);
          setDecisionCube(null);
          setElapsedMs(resp.elapsed_ms);

          if (isUnfiltered) {
            const map = new Map<string, number>();
            resp.screening.results.forEach((r, idx) =>
              map.set(r.perturbation_id, idx + 1),
            );
            setBaselineRanks(map);
          }
        } else {
          const resp = await postTarget(
            {
              context_id: activeQuery.context_id,
              target_genes: activeQuery.target_genes,
              direction: activeQuery.direction,
              top_k: 40,
              min_specificity: activeQuery.min_specificity,
              exclude_high_toxicity: safeOnly,
              clinical_phases: phases,
              max_promiscuity: maxPromiscuity,
            },
            ac.signal,
          );
          if (ac.signal.aborted) return;
          setScreening(resp.screening);
          setQueryRowIndex(null);
          setQueryCoords(null);
          setDiseasePole(null);
          setCrossLineage(null);
          setDecisionCube(resp.decision_cube);
          setElapsedMs(resp.elapsed_ms);

          if (isUnfiltered) {
            const map = new Map<string, number>();
            resp.screening.results.forEach((r, idx) =>
              map.set(r.perturbation_id, idx + 1),
            );
            setBaselineRanks(map);
          }
        }
      } catch (err) {
        if (!ac.signal.aborted) {
          setScreenError(
            err instanceof Error ? err.message : "Screening request failed.",
          );
        }
      } finally {
        if (!ac.signal.aborted) setScreenLoading(false);
      }
    };

    run();
    return () => ac.abort();
  }, [activeQuery, clinicalPhaseFilter, maxPromiscuity, safeOnly]);

  const activeCatalog = catalogs[activeQuery.context_id] ?? null;

  const selectedPair = useMemo(() => {
    if (!selectedId || !screening) return { candidate: null, diagnostic: null };
    const idx = screening.results.findIndex(
      (r) => r.perturbation_id === selectedId,
    );
    if (idx < 0) return { candidate: null, diagnostic: null };
    return {
      candidate: screening.results[idx],
      diagnostic: screening.candidate_diagnostics[idx] ?? null,
    };
  }, [screening, selectedId]);

  const handleSelectPerturbation = useCallback(
    (perturbationId: string) => {
      // If the user clicked a ranked candidate, open its dossier immediately
      const isRanked = screening?.results.some(
        (r) => r.perturbation_id === perturbationId,
      );
      if (isRanked) {
        if (perturbationId !== selectedId) {
          setExplainData(null);
          setExplainError(null);
        }
        setSelectedId(perturbationId);
        setMobileRailOpen(false);
        setDossierOpen(true);
        return;
      }
      // If user clicked a CRISPRi node in k562_aligned, run Mode A for that gene!
      if (activeCatalog) {
        const row = activeCatalog.perturbation_id.indexOf(perturbationId);
        if (row >= 0 && activeCatalog.modality[row] === "crispr_knockdown") {
          const sym = activeCatalog.name[row].trim().toUpperCase();
          setActiveQuery({
            kind: "mode_a",
            label: sym,
            subtitle: "Mode A · CRISPRi Phenocopy",
            context_id: activeCatalog.context_id,
            gene_symbol: sym,
            direction: "mimic",
          });
          return;
        }
      }
    },
    [activeCatalog, screening?.results, selectedId],
  );

  const buildExplainBody = useCallback(
    (
      candidateId: string,
      withExternal: boolean,
    ): ExplainRequest | null => {
      if (activeQuery.kind === "mode_c") return null;
      if (activeQuery.kind === "mode_a") {
        return {
          candidate_id: candidateId,
          context_id: activeQuery.context_id,
          gene_symbol: activeQuery.gene_symbol ?? null,
          perturbation_id: activeQuery.perturbation_id ?? null,
          direction: activeQuery.direction,
          enrichment_provider: withExternal ? "enrichr" : "none",
          include_literature: withExternal,
          literature_page_size: 5,
          max_leading_edge: 50,
        };
      }
      return {
        candidate_id: candidateId,
        context_id: activeQuery.context_id,
        cohort_id: activeQuery.cohort_id ?? null,
        up_genes: activeQuery.cohort_id ? null : activeQuery.up_genes ?? null,
        down_genes: activeQuery.cohort_id ? null : activeQuery.down_genes ?? null,
        lfc_map: activeQuery.cohort_id ? null : activeQuery.lfc_map ?? null,
        direction: activeQuery.direction,
        enrichment_provider: withExternal ? "enrichr" : "none",
        include_literature: withExternal,
        literature_page_size: 5,
        max_leading_edge: 50,
      };
    },
    [activeQuery],
  );

  const handleRequestExplain = useCallback(async () => {
    if (!selectedPair.candidate) return;
    const body = buildExplainBody(selectedPair.candidate.perturbation_id, true);
    if (!body) return;
    setExplainLoading(true);
    setExplainError(null);
    try {
      const resp = await postExplain(body);
      setExplainData(resp);
      setConstellationNodes(resp.gene_constellation);
    } catch (err) {
      setExplainError(
        err instanceof Error ? err.message : "Explanation request failed.",
      );
    } finally {
      setExplainLoading(false);
    }
  }, [buildExplainBody, selectedPair.candidate]);

  const handleOpenConstellation = useCallback(async () => {
    const cand = selectedPair.candidate;
    if (!cand) return;

    if (
      explainData &&
      explainData.explanation.candidate.perturbation_id === cand.perturbation_id &&
      explainData.gene_constellation.length > 0
    ) {
      setConstellationCandidate(cand);
      setConstellationNodes(explainData.gene_constellation);
      setPlateMode("constellation");
      setDossierOpen(false);
      return;
    }

    const body = buildExplainBody(cand.perturbation_id, false);
    if (!body) return;
    setConstellationLoading(true);
    try {
      const resp = await postExplain(body);
      setConstellationCandidate(cand);
      setConstellationNodes(resp.gene_constellation);
      setPlateMode("constellation");
      setDossierOpen(false);
    } catch (err) {
      setExplainError(
        err instanceof Error
          ? err.message
          : "Failed to compute 3D gene constellation.",
      );
    } finally {
      setConstellationLoading(false);
    }
  }, [buildExplainBody, explainData, selectedPair.candidate]);

  const handleExecuteQuery = useCallback((q: ActiveQueryDescriptor) => {
    setActiveTab("atlas");
    setActiveQuery(q);
  }, []);

  const activePresetId = useMemo(() => {
    return (
      QUICK_PRESETS.find((p) => {
        const pq = p.query;
        if (pq.kind !== activeQuery.kind) return false;
        if (pq.kind === "mode_a" && activeQuery.kind === "mode_a") {
          return (
            pq.gene_symbol === activeQuery.gene_symbol &&
            pq.context_id === activeQuery.context_id
          );
        }
        if (pq.kind === "mode_b" && activeQuery.kind === "mode_b") {
          return pq.cohort_id === activeQuery.cohort_id;
        }
        if (pq.kind === "mode_c" && activeQuery.kind === "mode_c") {
          return (
            pq.target_genes[0] === activeQuery.target_genes[0] &&
            pq.direction === activeQuery.direction &&
            pq.context_id === activeQuery.context_id
          );
        }
        return false;
      })?.id ?? null
    );
  }, [activeQuery]);

  return (
    <MotionConfig reducedMotion="user">
      <div
        className="relative flex h-full w-full flex-col overflow-hidden"
        style={{ backgroundColor: "var(--bg)", color: "var(--ink)" }}
      >
        {/* Ultra-subtle mineral paper grain (opacity 0.025, pointer-events: none) */}
        <PaperGrainOverlay />

        {/* Minimal 48px Top Bar */}
        <TopBar
          activeTab={activeTab}
          onTabChange={setActiveTab}
          theme={theme}
          onToggleTheme={() =>
            setTheme((t) => (t === "stone" ? "obsidian" : "stone"))
          }
          safeOnly={safeOnly}
          onToggleSafeOnly={() => setSafeOnly((s) => !s)}
          onOpenCommandPalette={() => setPaletteOpen(true)}
          onOpenZeroShot={() => setZeroShotOpen(true)}
          onOpenMobileRail={() => setMobileRailOpen(true)}
          version={health?.version}
        />

        {/* Primary Viewport */}
        <main className="relative flex min-h-0 flex-1 overflow-hidden">
          {activeTab === "benchmarks" ? (
            <div className="h-full w-full">
              <BenchmarksMonograph
                data={benchmarks}
                loading={benchmarksLoading}
                error={benchmarksError}
              />
            </div>
          ) : (
            <>
              {/* Layer 1: Calm ~80% Full-Bleed 3D Canvas */}
              <div className="relative min-w-0 flex-1">
                <SpatialCanvas
                  catalog={activeCatalog}
                  activeQuery={activeQuery}
                  results={screening?.results ?? []}
                  queryCoords={queryCoords}
                  queryRowIndex={queryRowIndex}
                  diseasePole={diseasePole}
                  decisionCube={decisionCube}
                  selectedId={selectedId}
                  onSelectPerturbation={handleSelectPerturbation}
                  safeOnly={safeOnly}
                  theme={theme}
                  plateMode={plateMode}
                  onExitConstellation={() => setPlateMode("atlas")}
                  constellationCandidate={constellationCandidate}
                  constellationNodes={constellationNodes}
                  elapsedMs={elapsedMs}
                  loading={screenLoading}
                />

                {/* Top-Left Floating Crisp 1px Preset Strip */}
                {plateMode === "atlas" && (
                  <div className="pointer-events-none absolute top-9 right-3 left-3 z-20 flex items-center gap-1 sm:left-4">
                    <div
                      className="editorial-scroll pointer-events-auto flex max-w-full flex-nowrap items-center gap-1 overflow-x-auto rounded-md p-1 sm:flex-wrap sm:overflow-visible"
                      style={{
                        backgroundColor: "var(--surface)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      {QUICK_PRESETS.map((preset) => {
                        const isActive = activePresetId === preset.id;
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            onClick={() => handleExecuteQuery(preset.query)}
                            title={preset.description}
                            className="flex shrink-0 items-center gap-1 rounded px-2 py-1 text-[11px] font-medium whitespace-nowrap transition-colors"
                            style={{
                              backgroundColor: isActive
                                ? "var(--ink)"
                                : "transparent",
                              color: isActive ? "var(--bg)" : "var(--ink-muted)",
                            }}
                          >
                            <span
                              className="font-mono-tabular text-[9px]"
                              style={{
                                opacity: isActive ? 0.72 : 0.6,
                              }}
                            >
                              {preset.modeTag}
                            </span>
                            <span>{preset.chipLabel}</span>
                          </button>
                        );
                      })}
                      <span
                        className="mx-0.5 h-4 w-[1px] shrink-0"
                        style={{ backgroundColor: "var(--border)" }}
                      />
                      <button
                        type="button"
                        onClick={() => setCustomQueryOpen(true)}
                        className="flex shrink-0 items-center gap-1 rounded px-2 py-1 text-[11px] font-medium whitespace-nowrap transition-colors hover:bg-[var(--surface-muted)]"
                        style={{ color: "var(--accent-bio)" }}
                      >
                        <SlidersHorizontal className="h-3 w-3 shrink-0" />
                        <span>Custom Query</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Bottom-Left Asymmetric Editorial Anchor + RUO + 1-Click Provenance */}
                <div className="pointer-events-none absolute bottom-3 left-3 z-20 max-w-[calc(100%-24px)] sm:bottom-4 sm:left-4">
                  <div className="pointer-events-auto">
                    <div
                      className="font-mono-tabular text-[10px] uppercase tracking-widest"
                      style={{ color: "var(--ink-subtle)" }}
                    >
                      {activeQuery.subtitle}
                    </div>
                    <h1 className="font-serif-editorial m-0 text-[38px] leading-[0.98] sm:text-[48px]">
                      {plateMode === "constellation" && constellationCandidate
                        ? constellationCandidate.name
                        : activeQuery.label}
                    </h1>
                    <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                      <span
                        className="font-mono-tabular"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        {activeQuery.context_id}
                        {activeCatalog
                          ? ` · ${activeCatalog.n_points.toLocaleString()} perts`
                          : ""}
                        {elapsedMs !== null ? ` · ${elapsedMs.toFixed(1)} ms` : ""}
                      </span>

                      <span
                        className="font-mono-tabular inline-flex items-center gap-1.5 rounded-[3px] px-2 py-0.5 text-[9.5px]"
                        style={{
                          backgroundColor: "var(--surface)",
                          border: "1px solid var(--border)",
                          color: "var(--ink-muted)",
                        }}
                        title="Research-Use-Only: computational hypotheses (~49% CellGemma signal ceiling); wet-lab validation required."
                      >
                        <span
                          className="inline-block h-1.5 w-1.5 rounded-full"
                          style={{ backgroundColor: "var(--accent-warn)" }}
                        />
                        <span>RUO · ~49% ceiling</span>
                      </span>

                      <button
                        type="button"
                        onClick={() => setProvenanceOpen((o) => !o)}
                        className="font-mono-tabular inline-flex cursor-pointer items-center gap-1.5 rounded-[3px] px-2 py-0.5 text-[9.5px] font-medium transition-colors hover:border-[var(--border-strong)]"
                        style={{
                          backgroundColor: provenanceOpen
                            ? "var(--accent-bio-soft)"
                            : "var(--surface)",
                          border: `1px solid ${
                            provenanceOpen ? "var(--accent-bio)" : "var(--border)"
                          }`,
                          color: provenanceOpen
                            ? "var(--accent-bio)"
                            : "var(--ink)",
                        }}
                      >
                        <span
                          className="inline-block h-1.5 w-1.5 rounded-full"
                          style={{ backgroundColor: "var(--accent-bio)" }}
                        />
                        <span>Provenance</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* 1-Click Provenance Popover */}
                <ProvenancePopover
                  open={provenanceOpen}
                  onClose={() => setProvenanceOpen(false)}
                  provenance={screening?.provenance ?? null}
                  ruoNotice={screening?.research_use_only_notice}
                />
              </div>

              {/* Layer 1 Right Ranked Index Rail */}
              <RankedRail
                activeQuery={activeQuery}
                screening={screening}
                baselineRanks={baselineRanks}
                crossLineage={crossLineage}
                selectedId={selectedId}
                onSelectCandidate={handleSelectPerturbation}
                clinicalPhaseFilter={clinicalPhaseFilter}
                onClinicalPhaseChange={setClinicalPhaseFilter}
                maxPromiscuity={maxPromiscuity}
                onMaxPromiscuityChange={setMaxPromiscuity}
                safeOnly={safeOnly}
                loading={screenLoading}
                error={screenError}
                mobileOpen={mobileRailOpen}
                onCloseMobile={() => setMobileRailOpen(false)}
              />
            </>
          )}
        </main>

        {/* Layer 2: Slide-Over Monograph Dossier */}
        <CandidateDossier
          open={dossierOpen && activeTab === "atlas"}
          onClose={() => setDossierOpen(false)}
          candidate={selectedPair.candidate}
          diagnostic={selectedPair.diagnostic}
          screening={screening}
          activeQuery={activeQuery}
          safeOnly={safeOnly}
          maxPromiscuity={maxPromiscuity}
          theme={theme}
          explainData={explainData}
          explainLoading={explainLoading}
          explainError={explainError}
          onRequestExplain={handleRequestExplain}
          onOpenConstellation={handleOpenConstellation}
          constellationLoading={constellationLoading}
        />

        {/* Layer 1/3: Global Command Palette (⌘K) */}
        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          k562Catalog={catalogs.k562_aligned ?? null}
          tahoeCatalog={catalogs.tahoe_solid ?? null}
          activeContext={activeQuery.context_id}
          cohorts={benchmarks?.cohorts_presets ?? []}
          onExecuteQuery={handleExecuteQuery}
        />

        {/* Layer 3: Custom Query Builder Drawer */}
        <CustomQueryDrawer
          open={customQueryOpen}
          onClose={() => setCustomQueryOpen(false)}
          k562Catalog={catalogs.k562_aligned ?? null}
          tahoeCatalog={catalogs.tahoe_solid ?? null}
          cohorts={benchmarks?.cohorts_presets ?? []}
          onExecuteQuery={handleExecuteQuery}
        />

        {/* Layer 3: Zero-Shot BYO Modal / Local GPU Drawer */}
        <ZeroShotDrawer
          open={zeroShotOpen}
          onClose={() => setZeroShotOpen(false)}
        />
      </div>
    </MotionConfig>
  );
};

export default App;
