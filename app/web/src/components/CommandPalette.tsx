import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Search, Dna, Pill, Activity, Target, Crosshair, X } from "lucide-react";
import type {
  ActiveQueryDescriptor,
  CatalogResponse,
  CohortPresetMeta,
  ContextId,
} from "../types/api";
import { QUICK_PRESETS, SPRING_CRISP } from "../lib/presets";

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  k562Catalog: CatalogResponse | null;
  tahoeCatalog: CatalogResponse | null;
  activeContext: ContextId;
  cohorts: CohortPresetMeta[];
  onExecuteQuery: (query: ActiveQueryDescriptor) => void;
}

interface PaletteItem {
  id: string;
  group: "Presets" | "CREEDS Cohorts (Mode B)" | "CRISPRi Genes (Mode A)" | "Drugs (Mode A)" | "Target Modulation (Mode C)";
  title: string;
  subtitle: string;
  badge: string;
  query: ActiveQueryDescriptor;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  k562Catalog,
  tahoeCatalog,
  activeContext,
  cohorts,
  onExecuteQuery,
}) => {
  const [search, setSearch] = useState("");
  const [cursor, setCursor] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setSearch("");
      setCursor(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const q = search.trim().toLowerCase();
    const out: PaletteItem[] = [];

    // 1. Quick Presets
    for (const p of QUICK_PRESETS) {
      if (
        !q ||
        p.chipLabel.toLowerCase().includes(q) ||
        p.description.toLowerCase().includes(q)
      ) {
        out.push({
          id: `preset-${p.id}`,
          group: "Presets",
          title: p.chipLabel,
          subtitle: p.description,
          badge: `Mode ${p.modeTag}`,
          query: p.query,
        });
      }
    }

    // 2. 7 CREEDS Cohorts (Mode B)
    for (const c of cohorts) {
      const label = `${c.disease_name ?? c.cohort_id} (${c.geo_id ?? c.creeds_id ?? ""})`;
      if (
        !q ||
        c.cohort_id.toLowerCase().includes(q) ||
        label.toLowerCase().includes(q)
      ) {
        const ctx: ContextId = c.context_id ?? "tahoe_solid";
        out.push({
          id: `cohort-${c.cohort_id}`,
          group: "CREEDS Cohorts (Mode B)",
          title: `${c.cohort_id.toUpperCase()} · ${c.geo_id ?? ""}`,
          subtitle: `${c.disease_name ?? ""} · ${c.n_up}↑/${c.n_down}↓ genes · ${ctx}`,
          badge: "Mode B",
          query: {
            kind: "mode_b",
            label: `${c.cohort_id.toUpperCase()} · ${c.geo_id ?? ""}`,
            subtitle: `Mode B · ${c.disease_name ?? c.cohort_id}`,
            context_id: ctx,
            cohort_id: c.cohort_id,
            direction: "reverse",
            include_cross_lineage_check: true,
          },
        });
      }
    }

    // 3. 428 CRISPRi Genes (Mode A in k562_aligned)
    if (k562Catalog) {
      let added = 0;
      for (const gene of k562Catalog.crispr_genes) {
        if (q && !gene.toLowerCase().includes(q)) continue;
        out.push({
          id: `crispr-${gene}`,
          group: "CRISPRi Genes (Mode A)",
          title: `${gene} CRISPRi`,
          subtitle: "Cross-modality CRISPRi → Small molecule phenocopy in k562_aligned",
          badge: "Mode A",
          query: {
            kind: "mode_a",
            label: gene,
            subtitle: "Mode A · CRISPRi Phenocopy",
            context_id: "k562_aligned",
            gene_symbol: gene,
            direction: "mimic",
          },
        });
        added += 1;
        if (added >= (q ? 14 : 6)) break;
      }
    }

    // 4. Drugs (Mode A drug-to-drug)
    const drugCat = activeContext === "tahoe_solid" ? tahoeCatalog ?? k562Catalog : k562Catalog ?? tahoeCatalog;
    if (drugCat && q.length >= 2) {
      let added = 0;
      for (let i = 0; i < drugCat.n_points; i++) {
        if (drugCat.modality[i] !== "small_molecule") continue;
        const name = drugCat.name[i];
        const moa = drugCat.moa[i] ?? "";
        if (
          !name.toLowerCase().includes(q) &&
          !moa.toLowerCase().includes(q)
        ) {
          continue;
        }
        out.push({
          id: `drug-${drugCat.perturbation_id[i]}`,
          group: "Drugs (Mode A)",
          title: name,
          subtitle: `${moa || "Unannotated MoA"} · Drug-to-drug phenocopy in ${drugCat.context_id}`,
          badge: "Mode A",
          query: {
            kind: "mode_a",
            label: name,
            subtitle: "Mode A · Drug Phenocopy",
            context_id: drugCat.context_id,
            perturbation_id: drugCat.perturbation_id[i],
            direction: "mimic",
          },
        });
        added += 1;
        if (added >= 10) break;
      }
    }

    // 5. Mode C Target Gene quick jump
    const vocabCat = tahoeCatalog ?? k562Catalog;
    if (vocabCat && q.length >= 2) {
      const upper = q.toUpperCase();
      let added = 0;
      for (const gene of vocabCat.gene_vocab) {
        if (!gene.startsWith(upper)) continue;
        out.push({
          id: `target-up-${gene}`,
          group: "Target Modulation (Mode C)",
          title: `${gene} ↑ (Upregulate)`,
          subtitle: `Mode C 3D Decision Cube in ${vocabCat.context_id}`,
          badge: "Mode C",
          query: {
            kind: "mode_c",
            label: `${gene} ↑`,
            subtitle: "Mode C · Target Upregulation",
            context_id: vocabCat.context_id,
            target_genes: [gene],
            direction: "up",
            min_specificity: null,
          },
        });
        out.push({
          id: `target-down-${gene}`,
          group: "Target Modulation (Mode C)",
          title: `${gene} ↓ (Downregulate)`,
          subtitle: `Mode C 3D Decision Cube in ${vocabCat.context_id}`,
          badge: "Mode C",
          query: {
            kind: "mode_c",
            label: `${gene} ↓`,
            subtitle: "Mode C · Target Downregulation",
            context_id: vocabCat.context_id,
            target_genes: [gene],
            direction: "down",
            min_specificity: null,
          },
        });
        added += 1;
        if (added >= 4) break;
      }
    }

    return out.slice(0, 36);
  }, [activeContext, cohorts, k562Catalog, search, tahoeCatalog]);

  useEffect(() => {
    setCursor(0);
  }, [search]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setCursor((c) => Math.min(items.length - 1, c + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setCursor((c) => Math.max(0, c - 1));
    } else if (e.key === "Enter" && items[cursor]) {
      e.preventDefault();
      onExecuteQuery(items[cursor].query);
      onClose();
    } else if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    }
  };

  const getIcon = (group: PaletteItem["group"]) => {
    switch (group) {
      case "Presets":
        return <Crosshair className="h-3.5 w-3.5" style={{ color: "var(--accent-bio)" }} />;
      case "CREEDS Cohorts (Mode B)":
        return <Activity className="h-3.5 w-3.5" style={{ color: "var(--accent-danger)" }} />;
      case "CRISPRi Genes (Mode A)":
        return <Dna className="h-3.5 w-3.5" style={{ color: "var(--accent-bio)" }} />;
      case "Drugs (Mode A)":
        return <Pill className="h-3.5 w-3.5" style={{ color: "var(--ink-muted)" }} />;
      case "Target Modulation (Mode C)":
        return <Target className="h-3.5 w-3.5" style={{ color: "var(--accent-bio)" }} />;
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50 flex items-start justify-center px-3 pt-[10vh]">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.14 }}
            className="fixed inset-0 bg-black/40"
            onClick={onClose}
            aria-hidden="true"
          />

          <motion.div
            initial={{ opacity: 0, y: -12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.98 }}
            transition={SPRING_CRISP}
            role="dialog"
            aria-label="PhenoCel Command Palette"
            className="relative z-10 flex w-full max-w-xl flex-col overflow-hidden rounded-lg"
            style={{
              backgroundColor: "var(--surface)",
              border: "1px solid var(--border-strong)",
              boxShadow: "var(--shadow-editorial)",
            }}
            onKeyDown={handleKeyDown}
          >
            {/* Input Bar */}
            <div
              className="flex items-center gap-2.5 border-b px-3.5 py-2.5"
              style={{ borderColor: "var(--border)" }}
            >
              <Search
                className="h-4 w-4 shrink-0"
                style={{ color: "var(--ink-subtle)" }}
              />
              <input
                ref={inputRef}
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search 428 genes, 2,763 drugs, 7 cohorts, or Mode C targets…"
                className="w-full border-0 bg-transparent text-[13px] outline-none focus-visible:!outline-none"
                style={{ color: "var(--ink)" }}
              />
              <button
                type="button"
                onClick={onClose}
                className="rounded p-1 hover:bg-[var(--surface-muted)]"
                aria-label="Close command palette"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Results */}
            <div className="editorial-scroll max-h-[58vh] overflow-y-auto p-1.5">
              {items.length === 0 ? (
                <div
                  className="py-8 text-center text-[12px]"
                  style={{ color: "var(--ink-muted)" }}
                >
                  No matching presets, genes, drugs, or cohorts.
                </div>
              ) : (
                items.map((item, idx) => {
                  const prevGroup = idx > 0 ? items[idx - 1].group : null;
                  const showHeader = item.group !== prevGroup;
                  const active = idx === cursor;
                  return (
                    <React.Fragment key={item.id}>
                      {showHeader && (
                        <div
                          className="font-mono-tabular px-2.5 pt-2.5 pb-1 text-[9.5px] font-semibold uppercase tracking-widest"
                          style={{ color: "var(--ink-subtle)" }}
                        >
                          {item.group}
                        </div>
                      )}
                      <button
                        type="button"
                        onMouseEnter={() => setCursor(idx)}
                        onClick={() => {
                          onExecuteQuery(item.query);
                          onClose();
                        }}
                        className="flex w-full items-center justify-between gap-3 rounded-md px-2.5 py-2 text-left transition-colors"
                        style={{
                          backgroundColor: active
                            ? "var(--surface-muted)"
                            : "transparent",
                        }}
                      >
                        <div className="flex min-w-0 items-center gap-2.5">
                          {getIcon(item.group)}
                          <div className="min-w-0">
                            <div className="truncate text-[12.5px] font-medium text-[var(--ink)]">
                              {item.title}
                            </div>
                            <div
                              className="truncate text-[10.5px]"
                              style={{ color: "var(--ink-muted)" }}
                            >
                              {item.subtitle}
                            </div>
                          </div>
                        </div>
                        <span
                          className="font-mono-tabular shrink-0 rounded px-1.5 py-0.5 text-[9.5px]"
                          style={{
                            backgroundColor: "var(--bg)",
                            border: "1px solid var(--border)",
                            color: "var(--ink-subtle)",
                          }}
                        >
                          {item.badge}
                        </span>
                      </button>
                    </React.Fragment>
                  );
                })
              )}
            </div>

            {/* Footer Hints */}
            <div
              className="font-mono-tabular flex items-center justify-between border-t px-3.5 py-1.5 text-[9.5px]"
              style={{
                borderColor: "var(--border)",
                backgroundColor: "var(--bg)",
                color: "var(--ink-subtle)",
              }}
            >
              <span>↑↓ Navigate · ↵ Run Query · Esc Close</span>
              <span>Zero-GPU CPU Index (&lt;15 ms)</span>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
};
