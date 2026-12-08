import React, { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { X, Copy, Check } from "lucide-react";
import { SPRING_CRISP } from "../lib/presets";

interface ZeroShotDrawerProps {
  open: boolean;
  onClose: () => void;
}

const SNIPPETS = {
  modal: `# 1. Deploy your own auto-scaling Modal L40S endpoint (scales to $0 idle)
modal deploy scripts/serve_modal_endpoint.py

# 2. Point PhenoCel CLI / MCP to your endpoint (Bearer fail-closed)
export PHENOCEL_REMOTE_URL="https://<your-workspace>--phenocel-cellgemma-endpoint-asgi-app.modal.run"
export PHENOCEL_REMOTE_TOKEN="<your-bearer-token>"

# 3. Simulate a novel SMILES or combination (marked domain_status="zero_shot_OOD")
phenocel simulate --smiles "CC(=O)Oc1ccccc1C(=O)O" --drug-name "NovelAnalog" \\
  --concentration-um 0.5 --context tahoe_solid --search-index`,

  localNf4: `# Local 12–16 GB GPU (Gate 5 default for small molecules: 9.02 GB VRAM, 1.15x 32-step decode probe)
# Automatically preserves lm_head, embeddings & all 85 PLE linears in bfloat16 (BNB_SKIP_MODULES)
pip install "phenocel[inference-local]"
export PHENOCEL_BACKEND="local_transformers"
export PHENOCEL_LOCAL_QUANTIZATION="nf4"
phenocel simulate --smiles "CC(=O)Oc1ccccc1C(=O)O" --drug-name "NovelAnalog" --concentration-um 0.5 --context tahoe_solid`,

  localInt8: `# Local GPU high-fidelity CRISPRi (Gate 5: 10.78 GB VRAM, 81.6% k562_crispr RBO retention)
export PHENOCEL_BACKEND="local_transformers"
export PHENOCEL_LOCAL_QUANTIZATION="int8"
phenocel simulate --modality crispr_knockdown --gene TP53 --context k562_aligned`,

  localBf16: `# Reference bf16 precision (GPU >= 24 GB VRAM, 14.40 GB model weights, zero precision warning)
export PHENOCEL_BACKEND="local_transformers"
export PHENOCEL_LOCAL_QUANTIZATION="bf16"
phenocel simulate --smiles "CC(=O)Oc1ccccc1C(=O)O" --drug-name "NovelAnalog" --concentration-um 0.5 --context tahoe_solid`,
};

export const ZeroShotDrawer: React.FC<ZeroShotDrawerProps> = ({
  open,
  onClose,
}) => {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const copy = (key: string, text: string) => {
    navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((k) => (k === key ? null : k)), 1800);
    });
  };

  return (
    <AnimatePresence>
      {open && (
        <div className="fixed inset-0 z-50 flex justify-end">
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
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={SPRING_CRISP}
            role="dialog"
            aria-label="Zero-Shot OOD Simulation Guide"
            className="relative z-10 flex h-full w-full max-w-[520px] flex-col border-l"
            style={{
              backgroundColor: "var(--surface)",
              borderColor: "var(--border-strong)",
              boxShadow: "var(--shadow-editorial)",
            }}
          >
            {/* Header */}
            <div
              className="flex shrink-0 items-start justify-between border-b px-6 py-4"
              style={{ borderColor: "var(--border)" }}
            >
              <div>
                <div className="flex items-center gap-2">
                  <span
                    className="inline-block h-[2px] w-5"
                    style={{ backgroundColor: "var(--accent-bio)" }}
                  />
                  <span
                    className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    Zero-Shot Forward Simulation · OOD Contract
                  </span>
                </div>
                <h2 className="font-serif-editorial m-0 mt-1.5 text-[28px] leading-tight">
                  Bring Your Own GPU or Modal
                </h2>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="cursor-pointer rounded p-1.5 transition-colors hover:bg-[var(--surface-muted)]"
                aria-label="Close Zero-Shot panel"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Body (Open Editorial Architecture — Zero Tinted Callout Boxes) */}
            <div className="editorial-scroll flex-1 overflow-y-auto px-6 py-5 text-[12px]">
              {/* Architecture & OOD Provenance Ledger */}
              <div className="space-y-4">
                <div
                  className="border-l-2 pl-3.5"
                  style={{ borderColor: "var(--accent-bio)" }}
                >
                  <div className="flex items-center gap-2">
                    <span
                      className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                      style={{ color: "var(--ink)" }}
                    >
                      Zero-GPU Public Space Architecture
                    </span>
                  </div>
                  <p
                    className="m-0 mt-1 text-[11.5px] leading-relaxed"
                    style={{ color: "var(--ink-muted)" }}
                  >
                    This hosted Spatial Atlas runs purely on a free CPU container
                    (zero PyTorch, zero paid GPU proxy). To simulate novel SMILES,
                    unseen drug combinations, or custom doses live with{" "}
                    <span className="font-mono-tabular text-[10.5px] text-[var(--ink)]">
                      google/cellgemma-e4b
                    </span>
                    , run your own serverless Modal endpoint or local GPU via
                    CLI/MCP.
                  </p>
                </div>

                <div
                  className="border-l-2 pl-3.5"
                  style={{ borderColor: "var(--accent-warn)" }}
                >
                  <div className="flex items-center gap-2">
                    <span
                      className="font-mono-tabular text-[9.5px] uppercase tracking-[0.14em]"
                      style={{ color: "var(--ink)" }}
                    >
                      Mandatory zero_shot_OOD Provenance Tag
                    </span>
                  </div>
                  <p
                    className="m-0 mt-1 text-[11.5px] leading-relaxed"
                    style={{ color: "var(--ink-muted)" }}
                  >
                    Every live forward simulation is automatically tagged{" "}
                    <span className="font-mono-tabular text-[10.5px] text-[var(--ink)]">
                      domain_status=&quot;zero_shot_OOD&quot;
                    </span>{" "}
                    with deterministic{" "}
                    <span className="font-mono-tabular text-[10.5px] text-[var(--ink)]">
                      prompt_sha256
                    </span>{" "}
                    and SQLite caching. Treat OOD extrapolations with heightened
                    skepticism (~49% CellGemma biological signal ceiling).
                  </p>
                </div>
              </div>

              {/* 01 · Modal Remote HTTP */}
              <section
                className="mt-6 border-t pt-5"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="mb-2.5 flex items-baseline justify-between gap-2">
                  <div>
                    <span
                      className="font-mono-tabular block text-[9.5px] uppercase tracking-[0.14em]"
                      style={{ color: "var(--ink-subtle)" }}
                    >
                      01 · Serverless Remote Endpoint
                    </span>
                    <h3 className="m-0 mt-0.5 text-[12.5px] font-medium text-[var(--ink)]">
                      Bring Your Own Modal Endpoint{" "}
                      <span
                        className="font-mono-tabular text-[10.5px] font-normal"
                        style={{ color: "var(--ink-muted)" }}
                      >
                        (bf16 · L40S)
                      </span>
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => copy("modal", SNIPPETS.modal)}
                    className="font-mono-tabular inline-flex shrink-0 cursor-pointer items-center gap-1 text-[10px] transition-colors hover:text-[var(--ink)]"
                    style={{
                      color:
                        copiedKey === "modal"
                          ? "var(--accent-bio)"
                          : "var(--ink-muted)",
                    }}
                  >
                    {copiedKey === "modal" ? (
                      <>
                        <Check className="h-3 w-3" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="h-3 w-3" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
                <pre
                  className="font-mono-tabular editorial-scroll m-0 overflow-x-auto rounded-[3px] border p-3 text-[10px] leading-relaxed"
                  style={{
                    borderColor: "var(--border)",
                    backgroundColor: "var(--bg)",
                    color: "var(--ink)",
                  }}
                >
                  {SNIPPETS.modal}
                </pre>
              </section>

              {/* 02 · Local GPU Gate 5 Policy */}
              <section
                className="mt-6 border-t pt-5 pb-3"
                style={{ borderColor: "var(--border)" }}
              >
                <div className="mb-4">
                  <span
                    className="font-mono-tabular block text-[9.5px] uppercase tracking-[0.14em]"
                    style={{ color: "var(--ink-subtle)" }}
                  >
                    02 · Local GPU Execution
                  </span>
                  <h3 className="m-0 mt-0.5 text-[12.5px] font-medium text-[var(--ink)]">
                    Gate 5 Quantization Policy{" "}
                    <span
                      className="font-mono-tabular text-[10.5px] font-normal"
                      style={{ color: "var(--accent-bio)" }}
                    >
                      · 85/85 PLE in bf16
                    </span>
                  </h3>
                </div>

                <div className="space-y-4">
                  {(
                    [
                      {
                        id: "nf4",
                        tier: "nf4",
                        vram: "9.02 GB",
                        role: "Default · Small Molecules",
                        dotColor: "var(--accent-bio)",
                        code: SNIPPETS.localNf4,
                      },
                      {
                        id: "int8",
                        tier: "int8",
                        vram: "10.78 GB",
                        role: "High-Fidelity Local CRISPRi",
                        dotColor: "var(--accent-warn)",
                        code: SNIPPETS.localInt8,
                      },
                      {
                        id: "bf16",
                        tier: "bf16",
                        vram: "14.40 GB",
                        role: "Reference Precision (≥24 GB)",
                        dotColor: "var(--ink)",
                        code: SNIPPETS.localBf16,
                      },
                    ] as const
                  ).map((item) => (
                    <div key={item.id} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-2">
                        <div className="flex items-center gap-2 text-[10.5px]">
                          <span
                            className="inline-block h-1.5 w-1.5 rounded-full"
                            style={{ backgroundColor: item.dotColor }}
                          />
                          <span className="font-mono-tabular font-medium text-[var(--ink)]">
                            {item.tier}
                          </span>
                          <span style={{ color: "var(--ink-muted)" }}>
                            {item.role}
                          </span>
                          <span
                            className="font-mono-tabular text-[9.5px]"
                            style={{ color: "var(--ink-subtle)" }}
                          >
                            · {item.vram}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => copy(item.id, item.code)}
                          className="font-mono-tabular inline-flex shrink-0 cursor-pointer items-center gap-1 text-[10px] transition-colors hover:text-[var(--ink)]"
                          style={{
                            color:
                              copiedKey === item.id
                                ? "var(--accent-bio)"
                                : "var(--ink-muted)",
                          }}
                        >
                          {copiedKey === item.id ? (
                            <Check className="h-3 w-3" />
                          ) : (
                            <Copy className="h-3 w-3" />
                          )}
                          <span>{copiedKey === item.id ? "Copied" : "Copy"}</span>
                        </button>
                      </div>
                      <pre
                        className="font-mono-tabular editorial-scroll m-0 overflow-x-auto rounded-[3px] border p-3 text-[10px] leading-relaxed"
                        style={{
                          borderColor: "var(--border)",
                          backgroundColor: "var(--bg)",
                          color: "var(--ink)",
                        }}
                      >
                        {item.code}
                      </pre>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
};
