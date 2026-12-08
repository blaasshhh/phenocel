import React from "react";
import { AnimatePresence, motion } from "motion/react";
import { X } from "lucide-react";
import type { ProvenanceBlock } from "../types/api";
import { SPRING_CRISP } from "../lib/presets";

interface ProvenancePopoverProps {
  open: boolean;
  onClose: () => void;
  provenance: ProvenanceBlock | null;
  ruoNotice?: string;
}

export const ProvenancePopover: React.FC<ProvenancePopoverProps> = ({
  open,
  onClose,
  provenance,
  ruoNotice,
}) => {
  return (
    <AnimatePresence>
      {open && provenance && (
        <motion.div
          initial={{ opacity: 0, y: 12, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: 8, scale: 0.98 }}
          transition={SPRING_CRISP}
          className="absolute bottom-14 left-3 z-40 w-[350px] max-w-[calc(100vw-24px)] rounded-[4px] p-4 text-[11px] sm:left-4 sm:w-[400px]"
          style={{
            backgroundColor: "var(--surface)",
            border: "1px solid var(--border-strong)",
            boxShadow: "var(--shadow-editorial)",
          }}
          role="dialog"
          aria-label="Screening Provenance & Guardrails"
        >
          <div
            className="mb-3 flex items-center justify-between border-b pb-2.5"
            style={{ borderColor: "var(--border)" }}
          >
            <div className="flex items-center gap-2">
              <span
                className="inline-block h-[2px] w-4"
                style={{ backgroundColor: "var(--accent-bio)" }}
              />
              <span className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em] text-[var(--ink)]">
                ProvenanceBlock ·{" "}
                {provenance.index_version
                  ? provenance.index_version.startsWith("v")
                    ? provenance.index_version
                    : `v${provenance.index_version}`
                  : "v0.1"}
              </span>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="cursor-pointer rounded p-0.5 transition-colors hover:bg-[var(--surface-muted)]"
              aria-label="Close provenance"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <dl className="m-0 divide-y text-[10.5px]" style={{ borderColor: "var(--border)" }}>
            {[
              { k: "model_id", v: provenance.model_id },
              { k: "revision", v: provenance.model_revision.slice(0, 12) },
              {
                k: "cell_context",
                v: `${provenance.context_id}${provenance.cell_lineage ? ` (${provenance.cell_lineage})` : ""}`,
              },
              { k: "decoder", v: provenance.decoder_name },
              {
                k: "sampling / dose",
                v: `n_repeats=${provenance.n_repeats}${provenance.concentration_um !== null ? ` · ${provenance.concentration_um} µM` : ""}`,
              },
            ].map((row, idx) => (
              <div
                key={row.k}
                className={`grid grid-cols-[112px_1fr] items-baseline gap-2 ${
                  idx === 0 ? "pb-1.5" : "py-1.5"
                }`}
                style={{ borderColor: "var(--border)" }}
              >
                <dt
                  className="font-mono-tabular text-[9.5px]"
                  style={{ color: "var(--ink-subtle)" }}
                >
                  {row.k}
                </dt>
                <dd className="font-mono-tabular m-0 truncate text-[var(--ink)]">
                  {row.v}
                </dd>
              </div>
            ))}

            <div
              className="grid grid-cols-[112px_1fr] items-baseline gap-2 py-1.5"
              style={{ borderColor: "var(--border)" }}
            >
              <dt
                className="font-mono-tabular text-[9.5px]"
                style={{ color: "var(--ink-subtle)" }}
              >
                precision
              </dt>
              <dd className="font-mono-tabular m-0 flex items-center gap-2 text-[var(--ink)]">
                <span>{provenance.quantization}</span>
                {provenance.precision_warning && (
                  <span
                    className="inline-flex items-center gap-1 text-[9.5px]"
                    style={{ color: "var(--accent-warn)" }}
                  >
                    <span
                      className="inline-block h-1.5 w-1.5 rounded-full"
                      style={{ backgroundColor: "var(--accent-warn)" }}
                    />
                    quantized
                  </span>
                )}
              </dd>
            </div>

            <div
              className="grid grid-cols-[112px_1fr] items-baseline gap-2 pt-1.5"
              style={{ borderColor: "var(--border)" }}
            >
              <dt
                className="font-mono-tabular text-[9.5px]"
                style={{ color: "var(--ink-subtle)" }}
              >
                domain_status
              </dt>
              <dd
                className="font-mono-tabular m-0 inline-flex items-center gap-1.5 text-[10px]"
                style={{
                  color:
                    provenance.domain_status === "in_distribution"
                      ? "var(--accent-bio)"
                      : "var(--accent-warn)",
                }}
              >
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    backgroundColor:
                      provenance.domain_status === "in_distribution"
                        ? "var(--accent-bio)"
                        : "var(--accent-warn)",
                  }}
                />
                {provenance.domain_status}
              </dd>
            </div>
          </dl>

          {provenance.precision_warning && (
            <p
              className="mt-3 mb-0 border-l-2 pl-3 text-[10px] leading-snug"
              style={{
                borderColor: "var(--accent-warn)",
                color: "var(--ink-muted)",
              }}
            >
              {provenance.precision_warning}
            </p>
          )}

          <div
            className="mt-3 border-t pt-3"
            style={{ borderColor: "var(--border)" }}
          >
            <div
              className="border-l-2 pl-3 text-[10px] leading-relaxed"
              style={{
                borderColor: "var(--accent-warn)",
                color: "var(--ink-muted)",
              }}
            >
              <div className="font-mono-tabular text-[9px] uppercase tracking-[0.14em] text-[var(--ink)]">
                Research-Use-Only · ~49% Signal Ceiling
              </div>
              <p className="m-0 mt-1">
                {ruoNotice ?? provenance.research_use_only_notice} Always verify
                prioritized hypotheses across multiple cell lineages and in
                wet-lab experiments.
              </p>
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
