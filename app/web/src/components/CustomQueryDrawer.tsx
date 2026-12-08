import React, { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { X, Upload, Play, Dna, Activity, Target } from "lucide-react";
import type {
  ActiveQueryDescriptor,
  CatalogResponse,
  CohortPresetMeta,
  ContextId,
  Direction,
  TargetDirection,
} from "../types/api";
import { SPRING_CRISP } from "../lib/presets";

interface CustomQueryDrawerProps {
  open: boolean;
  onClose: () => void;
  k562Catalog: CatalogResponse | null;
  tahoeCatalog: CatalogResponse | null;
  cohorts: CohortPresetMeta[];
  onExecuteQuery: (query: ActiveQueryDescriptor) => void;
}

type QueryTab = "mode_a" | "mode_b" | "mode_c";

function parseGeneList(raw: string): string[] {
  return raw
    .split(/[\s,;]+/)
    .map((g) => g.trim().toUpperCase())
    .filter(Boolean);
}

function parseLfcCsv(text: string): Record<string, number> {
  const out: Record<string, number> = {};
  const lines = text.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const parts = trimmed.split(/[\t,;]+/);
    if (parts.length < 2) continue;
    const gene = parts[0].trim().toUpperCase();
    const val = Number(parts[1].trim());
    if (gene && Number.isFinite(val)) {
      out[gene] = val;
    }
  }
  return out;
}

export const CustomQueryDrawer: React.FC<CustomQueryDrawerProps> = ({
  open,
  onClose,
  k562Catalog,
  tahoeCatalog,
  cohorts,
  onExecuteQuery,
}) => {
  const [tab, setTab] = useState<QueryTab>("mode_a");

  // Mode A state
  const [modeASource, setModeASource] = useState<"crispr" | "drug">("crispr");
  const [modeAContext, setModeAContext] = useState<ContextId>("k562_aligned");
  const [modeADirection, setModeADirection] = useState<Direction>("mimic");
  const [crisprInput, setCrisprInput] = useState("MTOR");
  const [drugInput, setDrugInput] = useState("");

  // Mode B state
  const [modeBContext, setModeBContext] = useState<ContextId>("tahoe_solid");
  const [upGenesText, setUpGenesText] = useState("");
  const [downGenesText, setDownGenesText] = useState("");
  const [lfcMap, setLfcMap] = useState<Record<string, number> | null>(null);
  const [lfcFileName, setLfcFileName] = useState<string | null>(null);
  const [crossLineage, setCrossLineage] = useState(true);
  const [dragActive, setDragActive] = useState(false);

  // Mode C state
  const [modeCContext, setModeCContext] = useState<ContextId>("tahoe_solid");
  const [targetGeneInput, setTargetGeneInput] = useState("GPNMB");
  const [targetDir, setTargetDir] = useState<TargetDirection>("up");
  const [minSpec, setMinSpec] = useState("");

  const [formError, setFormError] = useState<string | null>(null);

  const crisprMatches = useMemo(() => {
    if (!k562Catalog) return [];
    const q = crisprInput.trim().toUpperCase();
    if (!q) return k562Catalog.crispr_genes.slice(0, 12);
    return k562Catalog.crispr_genes
      .filter((g) => g.includes(q))
      .slice(0, 12);
  }, [crisprInput, k562Catalog]);

  const drugMatches = useMemo(() => {
    const cat = modeAContext === "tahoe_solid" ? tahoeCatalog : k562Catalog;
    if (!cat) return [];
    const q = drugInput.trim().toLowerCase();
    if (q.length < 2) return [];
    const out: { id: string; name: string; moa: string | null }[] = [];
    for (let i = 0; i < cat.n_points; i++) {
      if (cat.modality[i] !== "small_molecule") continue;
      if (cat.name[i].toLowerCase().includes(q)) {
        out.push({
          id: cat.perturbation_id[i],
          name: cat.name[i],
          moa: cat.moa[i],
        });
        if (out.length >= 10) break;
      }
    }
    return out;
  }, [drugInput, k562Catalog, modeAContext, tahoeCatalog]);

  const targetVocabMatches = useMemo(() => {
    const cat = modeCContext === "tahoe_solid" ? tahoeCatalog : k562Catalog;
    if (!cat) return [];
    const q = targetGeneInput.trim().toUpperCase();
    if (!q) return [];
    return cat.gene_vocab.filter((g) => g.startsWith(q)).slice(0, 12);
  }, [k562Catalog, modeCContext, tahoeCatalog, targetGeneInput]);

  const handleFileDrop = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      const parsed = parseLfcCsv(text);
      const count = Object.keys(parsed).length;
      if (count === 0) {
        setFormError("Could not parse any valid `gene,lfc` rows from file.");
      } else {
        setFormError(null);
        setLfcMap(parsed);
        setLfcFileName(`${file.name} (${count.toLocaleString()} genes)`);
      }
    };
    reader.readAsText(file);
  };

  const handleRunModeA = () => {
    setFormError(null);
    if (modeASource === "crispr") {
      const sym = crisprInput.trim().toUpperCase();
      if (!sym) {
        setFormError("Enter a valid HGNC CRISPRi gene symbol.");
        return;
      }
      onExecuteQuery({
        kind: "mode_a",
        label: sym,
        subtitle: `Mode A · CRISPRi ${modeADirection === "mimic" ? "Phenocopy" : "Antagonist"}`,
        context_id: "k562_aligned",
        gene_symbol: sym,
        direction: modeADirection,
      });
      onClose();
    } else {
      const cat = modeAContext === "tahoe_solid" ? tahoeCatalog : k562Catalog;
      const q = drugInput.trim().toLowerCase();
      if (!cat || !q) {
        setFormError("Select or type a catalog drug name.");
        return;
      }
      const idx = cat.name.findIndex(
        (n, i) =>
          cat.modality[i] === "small_molecule" && n.toLowerCase() === q,
      );
      const fallbackIdx =
        idx >= 0
          ? idx
          : cat.name.findIndex(
              (n, i) =>
                cat.modality[i] === "small_molecule" &&
                n.toLowerCase().includes(q),
            );
      if (fallbackIdx < 0) {
        setFormError(`No small molecule matching "${drugInput}" in ${modeAContext}.`);
        return;
      }
      onExecuteQuery({
        kind: "mode_a",
        label: cat.name[fallbackIdx],
        subtitle: `Mode A · Drug ${modeADirection === "mimic" ? "Phenocopy" : "Antagonist"}`,
        context_id: modeAContext,
        perturbation_id: cat.perturbation_id[fallbackIdx],
        direction: modeADirection,
      });
      onClose();
    }
  };

  const handleRunModeB = () => {
    setFormError(null);
    if (lfcMap && Object.keys(lfcMap).length > 0) {
      onExecuteQuery({
        kind: "mode_b",
        label: lfcFileName ? lfcFileName.split(" ")[0] : "Custom LFC",
        subtitle: "Mode B · Continuous LFC Reversal",
        context_id: modeBContext,
        lfc_map: lfcMap,
        direction: "reverse",
        include_cross_lineage_check: crossLineage,
      });
      onClose();
      return;
    }
    const up = parseGeneList(upGenesText);
    const down = parseGeneList(downGenesText);
    if (up.length === 0 && down.length === 0) {
      setFormError(
        "Paste UP/DOWN HGNC gene symbols, drop a gene,lfc CSV/TSV, or click a CREEDS cohort card.",
      );
      return;
    }
    onExecuteQuery({
      kind: "mode_b",
      label: `Custom Sig (${up.length}↑/${down.length}↓)`,
      subtitle: "Mode B · Custom Signature Reversal",
      context_id: modeBContext,
      up_genes: up,
      down_genes: down,
      direction: "reverse",
      include_cross_lineage_check: crossLineage,
    });
    onClose();
  };

  const handleRunModeC = () => {
    setFormError(null);
    const genes = parseGeneList(targetGeneInput);
    if (genes.length === 0) {
      setFormError("Enter at least one HGNC target gene symbol.");
      return;
    }
    const parsedMinSpec = minSpec.trim() ? Number(minSpec.trim()) : null;
    if (parsedMinSpec !== null && !Number.isFinite(parsedMinSpec)) {
      setFormError("min_specificity must be a valid number.");
      return;
    }
    onExecuteQuery({
      kind: "mode_c",
      label: `${genes.slice(0, 2).join(" + ")} ${targetDir === "up" ? "↑" : "↓"}`,
      subtitle: "Mode C · Target Modulation Cube",
      context_id: modeCContext,
      target_genes: genes,
      direction: targetDir,
      min_specificity: parsedMinSpec,
    });
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50 flex justify-start">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.15 }}
            className="fixed inset-0 bg-black/40"
            onClick={onClose}
            aria-hidden="true"
          />

          <motion.div
            initial={{ x: "-100%" }}
            animate={{ x: 0 }}
            exit={{ x: "-100%" }}
            transition={SPRING_CRISP}
            role="dialog"
            aria-label="Custom Screening Query Builder"
            className="relative z-10 flex h-full w-full max-w-[480px] flex-col border-r"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border-strong)",
              boxShadow: "var(--shadow-editorial)",
            }}
          >
            {/* Header */}
            <div
              className="flex shrink-0 items-center justify-between border-b px-5 py-3.5"
              style={{ borderColor: "var(--border)" }}
            >
              <div>
                <div
                  className="font-mono-tabular text-[9.5px] uppercase tracking-widest"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  QUERY BUILDER · MODES A / B / C
                </div>
                <h2 className="font-serif-editorial m-0 text-[24px] leading-tight">
                  Custom Screening Query
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded p-1.5 hover:bg-[var(--surface-muted)]"
                aria-label="Close query builder"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Mode Switcher */}
            <div
              className="grid shrink-0 grid-cols-3 border-b"
              style={{ borderColor: "var(--border)" }}
            >
              {(
                [
                  { id: "mode_a", label: "Mode A", sub: "Phenocopy", icon: Dna },
                  { id: "mode_b", label: "Mode B", sub: "Reversal", icon: Activity },
                  { id: "mode_c", label: "Mode C", sub: "Target Cube", icon: Target },
                ] as const
              ).map((m) => {
                const Icon = m.icon;
                const active = tab === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      setTab(m.id);
                      setFormError(null);
                    }}
                    className="relative flex flex-col items-center gap-0.5 py-2.5 text-center transition-colors"
                    style={{
                      backgroundColor: active
                        ? "var(--surface)"
                        : "var(--surface-muted)",
                      color: active ? "var(--ink)" : "var(--ink-muted)",
                    }}
                  >
                    <span className="flex items-center gap-1 text-[12px] font-medium">
                      <Icon
                        className="h-3.5 w-3.5"
                        style={{
                          color: active ? "var(--accent-bio)" : "var(--ink-subtle)",
                        }}
                      />
                      {m.label}
                    </span>
                    <span
                      className="text-[10px]"
                      style={{ color: "var(--ink-subtle)" }}
                    >
                      {m.sub}
                    </span>
                    {active && (
                      <span
                        className="absolute right-0 bottom-0 left-0 h-[2px]"
                        style={{ backgroundColor: "var(--accent-bio)" }}
                      />
                    )}
                  </button>
                );
              })}
            </div>

            {/* Body */}
            <div className="editorial-scroll flex-1 space-y-4 overflow-y-auto px-5 py-4">
              {formError && (
                <div
                  className="border-l-2 pl-3 text-[11px] leading-snug"
                  style={{
                    borderColor: "var(--accent-danger)",
                    color: "var(--accent-danger)",
                  }}
                >
                  {formError}
                </div>
              )}

              {/* MODE A */}
              {tab === "mode_a" && (
                <div className="space-y-4 text-[12px]">
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setModeASource("crispr");
                        setModeAContext("k562_aligned");
                      }}
                      className="rounded-md border px-3 py-2 text-left"
                      style={{
                        borderColor:
                          modeASource === "crispr"
                            ? "var(--accent-bio)"
                            : "var(--border)",
                        backgroundColor:
                          modeASource === "crispr"
                            ? "var(--accent-bio-soft)"
                            : "var(--bg)",
                      }}
                    >
                      <div className="font-medium">CRISPRi → Drug</div>
                      <div
                        className="text-[10px]"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        428 K562 knockdowns
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => setModeASource("drug")}
                      className="rounded-md border px-3 py-2 text-left"
                      style={{
                        borderColor:
                          modeASource === "drug"
                            ? "var(--accent-bio)"
                            : "var(--border)",
                        backgroundColor:
                          modeASource === "drug"
                            ? "var(--accent-bio-soft)"
                            : "var(--bg)",
                      }}
                    >
                      <div className="font-medium">Drug → Drug</div>
                      <div
                        className="text-[10px]"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        2,763 clinical compounds
                      </div>
                    </button>
                  </div>

                  {modeASource === "crispr" ? (
                    <div>
                      <label className="mb-1 block text-[11px] font-medium">
                        CRISPRi Gene Symbol (k562_aligned)
                      </label>
                      <input
                        type="text"
                        value={crisprInput}
                        onChange={(e) => setCrisprInput(e.target.value.toUpperCase())}
                        placeholder="e.g. MTOR, PSMB5, HDAC1, ABL1, BCR"
                        className="font-mono-tabular w-full rounded-md border px-3 py-2 text-[12px]"
                        style={{
                          borderColor: "var(--border-strong)",
                          backgroundColor: "var(--bg)",
                        }}
                      />
                      <div className="mt-2 flex flex-wrap gap-1">
                        {crisprMatches.map((g) => (
                          <button
                            key={g}
                            type="button"
                            onClick={() => setCrisprInput(g)}
                            className="font-mono-tabular rounded px-2 py-0.5 text-[10.5px] transition-colors hover:border-[var(--accent-bio)]"
                            style={{
                              backgroundColor:
                                crisprInput === g
                                  ? "var(--accent-bio-soft)"
                                  : "var(--surface-muted)",
                              border: `1px solid ${
                                crisprInput === g
                                  ? "var(--accent-bio)"
                                  : "var(--border)"
                              }`,
                            }}
                          >
                            {g}
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <>
                      <div>
                        <label className="mb-1 block text-[11px] font-medium">
                          Cell Context
                        </label>
                        <select
                          value={modeAContext}
                          onChange={(e) => setModeAContext(e.target.value as ContextId)}
                          className="w-full rounded-md border px-3 py-2 text-[12px]"
                          style={{
                            borderColor: "var(--border-strong)",
                            backgroundColor: "var(--bg)",
                          }}
                        >
                          <option value="k562_aligned">k562_aligned (Myeloid)</option>
                          <option value="tahoe_solid">tahoe_solid (Solid Tumor)</option>
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] font-medium">
                          Query Small Molecule
                        </label>
                        <input
                          type="text"
                          value={drugInput}
                          onChange={(e) => setDrugInput(e.target.value)}
                          placeholder="Type drug name (e.g. Everolimus, Vorinostat, Imatinib)…"
                          className="w-full rounded-md border px-3 py-2 text-[12px]"
                          style={{
                            borderColor: "var(--border-strong)",
                            backgroundColor: "var(--bg)",
                          }}
                        />
                        {drugMatches.length > 0 && (
                          <div
                            className="mt-1.5 divide-y rounded-md border"
                            style={{
                              borderColor: "var(--border)",
                              backgroundColor: "var(--bg)",
                            }}
                          >
                            {drugMatches.map((d) => (
                              <button
                                key={d.id}
                                type="button"
                                onClick={() => setDrugInput(d.name)}
                                className="flex w-full items-center justify-between px-2.5 py-1.5 text-left text-[11.5px] hover:bg-[var(--surface-muted)]"
                                style={{ borderColor: "var(--border)" }}
                              >
                                <span className="font-medium">{d.name}</span>
                                <span
                                  className="truncate pl-2 text-[10px]"
                                  style={{ color: "var(--ink-subtle)" }}
                                >
                                  {d.moa ?? ""}
                                </span>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </>
                  )}

                  <div>
                    <label className="mb-1 block text-[11px] font-medium">
                      Connectivity Direction
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      {(["mimic", "reverse"] as const).map((dir) => (
                        <button
                          key={dir}
                          type="button"
                          onClick={() => setModeADirection(dir)}
                          className="rounded-md border px-3 py-1.5 text-[11.5px] font-medium"
                          style={{
                            borderColor:
                              modeADirection === dir
                                ? "var(--accent-bio)"
                                : "var(--border)",
                            backgroundColor:
                              modeADirection === dir
                                ? "var(--accent-bio-soft)"
                                : "var(--bg)",
                          }}
                        >
                          {dir === "mimic" ? "Mimic (τ > 0)" : "Antagonist (τ < 0)"}
                        </button>
                      ))}
                    </div>
                  </div>

                  <button
                    type="button"
                    onClick={handleRunModeA}
                    className="flex w-full items-center justify-center gap-2 rounded-md px-4 py-2.5 text-[12px] font-medium"
                    style={{
                      backgroundColor: "var(--ink)",
                      color: "var(--bg)",
                    }}
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Run Mode A Screen</span>
                  </button>
                </div>
              )}

              {/* MODE B */}
              {tab === "mode_b" && (
                <div className="space-y-4 text-[12px]">
                  {/* 7 CREEDS Human Cohorts 1-click cards */}
                  <div>
                    <div
                      className="font-mono-tabular mb-2 text-[10px] font-semibold uppercase tracking-wider"
                      style={{ color: "var(--ink-subtle)" }}
                    >
                      7 Frozen CREEDS / GEO Human Cancer Cohorts (1-Click)
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {cohorts.map((coh) => {
                        const ctx: ContextId = coh.context_id ?? "tahoe_solid";
                        return (
                          <button
                            key={coh.cohort_id}
                            type="button"
                            onClick={() => {
                              onExecuteQuery({
                                kind: "mode_b",
                                label: `${coh.cohort_id.toUpperCase()} · ${coh.geo_id ?? ""}`,
                                subtitle: `Mode B · ${coh.disease_name ?? coh.cohort_id}`,
                                context_id: ctx,
                                cohort_id: coh.cohort_id,
                                direction: "reverse",
                                include_cross_lineage_check: crossLineage,
                              });
                              onClose();
                            }}
                            className="rounded-md border p-2 text-left transition-colors hover:border-[var(--accent-bio)]"
                            style={{
                              borderColor: "var(--border)",
                              backgroundColor: "var(--bg)",
                            }}
                          >
                            <div className="flex items-center justify-between">
                              <span className="font-mono-tabular text-[11px] font-semibold uppercase">
                                {coh.cohort_id}
                              </span>
                              <span
                                className="font-mono-tabular text-[9.5px]"
                                style={{ color: "var(--ink-subtle)" }}
                              >
                                {coh.geo_id}
                              </span>
                            </div>
                            <div
                              className="mt-0.5 truncate text-[10px]"
                              style={{ color: "var(--ink-muted)" }}
                            >
                              {coh.disease_name}
                            </div>
                            <div
                              className="font-mono-tabular mt-1 text-[9.5px]"
                              style={{ color: "var(--ink-subtle)" }}
                            >
                              {ctx} · {coh.n_up}↑/{coh.n_down}↓
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Custom signature / CSV upload */}
                  <div
                    className="space-y-3 border-t pt-3.5"
                    style={{ borderColor: "var(--border)" }}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-[11px] font-medium">
                        Target Lineage Context
                      </label>
                      <select
                        value={modeBContext}
                        onChange={(e) => setModeBContext(e.target.value as ContextId)}
                        className="rounded border px-2 py-1 text-[11px]"
                        style={{
                          borderColor: "var(--border-strong)",
                          backgroundColor: "var(--bg)",
                        }}
                      >
                        <option value="tahoe_solid">tahoe_solid (Solid Tumor)</option>
                        <option value="k562_aligned">k562_aligned (Myeloid)</option>
                      </select>
                    </div>

                    {/* Drag-and-drop CSV/TSV */}
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setDragActive(true);
                      }}
                      onDragLeave={() => setDragActive(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setDragActive(false);
                        const file = e.dataTransfer.files?.[0];
                        if (file) handleFileDrop(file);
                      }}
                      className="rounded-md border border-dashed p-3 text-center transition-colors"
                      style={{
                        borderColor: dragActive
                          ? "var(--accent-bio)"
                          : "var(--border-strong)",
                        backgroundColor: dragActive
                          ? "var(--accent-bio-soft)"
                          : "var(--bg)",
                      }}
                    >
                      <Upload
                        className="mx-auto h-4 w-4"
                        style={{ color: "var(--ink-muted)" }}
                      />
                      <p className="mt-1 mb-0 text-[11px]">
                        Drag & drop <span className="font-mono-tabular">gene,lfc</span>{" "}
                        CSV/TSV or{" "}
                        <label
                          className="cursor-pointer underline"
                          style={{ color: "var(--accent-bio)" }}
                        >
                          browse
                          <input
                            type="file"
                            accept=".csv,.tsv,.txt"
                            className="hidden"
                            onChange={(e) => {
                              const f = e.target.files?.[0];
                              if (f) handleFileDrop(f);
                            }}
                          />
                        </label>
                      </p>
                      {lfcFileName && (
                        <div className="font-mono-tabular mt-1.5 flex items-center justify-center gap-2 text-[10.5px]">
                          <span style={{ color: "var(--accent-bio)" }}>
                            Loaded: {lfcFileName}
                          </span>
                          <button
                            type="button"
                            onClick={() => {
                              setLfcMap(null);
                              setLfcFileName(null);
                            }}
                            className="underline"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            clear
                          </button>
                        </div>
                      )}
                    </div>

                    {/* UP / DOWN text areas */}
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="mb-1 block text-[10.5px] font-medium">
                          Disease UP genes
                        </label>
                        <textarea
                          rows={4}
                          value={upGenesText}
                          onChange={(e) => {
                            setUpGenesText(e.target.value);
                            setLfcMap(null);
                            setLfcFileName(null);
                          }}
                          placeholder={"MYC\nCCND1\nCDK4"}
                          className="font-mono-tabular w-full rounded-md border p-2 text-[11px]"
                          style={{
                            borderColor: "var(--border-strong)",
                            backgroundColor: "var(--bg)",
                          }}
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-[10.5px] font-medium">
                          Disease DOWN genes
                        </label>
                        <textarea
                          rows={4}
                          value={downGenesText}
                          onChange={(e) => {
                            setDownGenesText(e.target.value);
                            setLfcMap(null);
                            setLfcFileName(null);
                          }}
                          placeholder={"CDKN1A\nTP53\nGADD45A"}
                          className="font-mono-tabular w-full rounded-md border p-2 text-[11px]"
                          style={{
                            borderColor: "var(--border-strong)",
                            backgroundColor: "var(--bg)",
                          }}
                        />
                      </div>
                    </div>

                    <label className="flex items-center gap-2 text-[11.5px]">
                      <input
                        type="checkbox"
                        checked={crossLineage}
                        onChange={(e) => setCrossLineage(e.target.checked)}
                      />
                      <span>
                        Run cross-lineage check against sibling context
                      </span>
                    </label>

                    <button
                      type="button"
                      onClick={handleRunModeB}
                      className="flex w-full items-center justify-center gap-2 rounded-md px-4 py-2.5 text-[12px] font-medium"
                      style={{
                        backgroundColor: "var(--ink)",
                        color: "var(--bg)",
                      }}
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>Reverse Custom Disease Signature</span>
                    </button>
                  </div>
                </div>
              )}

              {/* MODE C */}
              {tab === "mode_c" && (
                <div className="space-y-4 text-[12px]">
                  <div>
                    <label className="mb-1 block text-[11px] font-medium">
                      Cell Context
                    </label>
                    <select
                      value={modeCContext}
                      onChange={(e) => setModeCContext(e.target.value as ContextId)}
                      className="w-full rounded-md border px-3 py-2 text-[12px]"
                      style={{
                        borderColor: "var(--border-strong)",
                        backgroundColor: "var(--bg)",
                      }}
                    >
                      <option value="tahoe_solid">
                        tahoe_solid (19,720 genes · EGFR=0.895, GPNMB=0.001)
                      </option>
                      <option value="k562_aligned">
                        k562_aligned (18,127 genes · MYC=1.364, HBG2=2.503, EGFR=0.0)
                      </option>
                    </select>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] font-medium">
                      Target Gene(s) (HGNC, comma or space separated)
                    </label>
                    <input
                      type="text"
                      value={targetGeneInput}
                      onChange={(e) => setTargetGeneInput(e.target.value.toUpperCase())}
                      placeholder="e.g. GPNMB, EGFR, MYC, HBG2"
                      className="font-mono-tabular w-full rounded-md border px-3 py-2 text-[12px]"
                      style={{
                        borderColor: "var(--border-strong)",
                        backgroundColor: "var(--bg)",
                      }}
                    />
                    {targetVocabMatches.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1">
                        {targetVocabMatches.map((g) => (
                          <button
                            key={g}
                            type="button"
                            onClick={() => setTargetGeneInput(g)}
                            className="font-mono-tabular rounded px-2 py-0.5 text-[10.5px]"
                            style={{
                              backgroundColor: "var(--surface-muted)",
                              border: "1px solid var(--border)",
                            }}
                          >
                            {g}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] font-medium">
                      Desired Modulation Direction
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      {(["up", "down"] as const).map((d) => (
                        <button
                          key={d}
                          type="button"
                          onClick={() => setTargetDir(d)}
                          className="rounded-md border px-3 py-1.5 text-[11.5px] font-medium"
                          style={{
                            borderColor:
                              targetDir === d
                                ? "var(--accent-bio)"
                                : "var(--border)",
                            backgroundColor:
                              targetDir === d
                                ? "var(--accent-bio-soft)"
                                : "var(--bg)",
                          }}
                        >
                          {d === "up" ? "Upregulate (↑)" : "Downregulate (↓)"}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <label className="mb-1 block text-[11px] font-medium">
                      Min Off-Target Specificity (optional)
                    </label>
                    <input
                      type="text"
                      value={minSpec}
                      onChange={(e) => setMinSpec(e.target.value)}
                      placeholder="e.g. 0.50"
                      className="font-mono-tabular w-full rounded-md border px-3 py-2 text-[12px]"
                      style={{
                        borderColor: "var(--border-strong)",
                        backgroundColor: "var(--bg)",
                      }}
                    />
                  </div>

                  <div
                    className="border-l-2 pl-3 text-[10.5px] leading-relaxed"
                    style={{
                      borderColor: "var(--accent-warn)",
                      color: "var(--ink-muted)",
                    }}
                  >
                    Stage 2 ExpressionDecoder enforces non-negative predicted
                    expression. Targets with 0.0 basal expression (e.g. GPNMB in
                    tahoe_solid, EGFR in k562_aligned) cannot yield negative LFC
                    rows; the 3D Decision Cube renders the LFC=0.0 soft-clamp
                    wall explicitly.
                  </div>

                  <button
                    type="button"
                    onClick={handleRunModeC}
                    className="flex w-full items-center justify-center gap-2 rounded-md px-4 py-2.5 text-[12px] font-medium"
                    style={{
                      backgroundColor: "var(--ink)",
                      color: "var(--bg)",
                    }}
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Morph to 3D Decision Cube</span>
                  </button>
                </div>
              )}
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
};
