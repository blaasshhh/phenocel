import type { ActiveQueryDescriptor, MatchResult } from "../types/api";

export const SPRING_CRISP = {
  type: "spring" as const,
  stiffness: 320,
  damping: 32,
  mass: 0.8,
};

export const EASE_EXPO_OUT = [0.19, 1, 0.22, 1] as const;

export interface QuickPreset {
  id: string;
  chipLabel: string;
  modeTag: "A" | "B" | "C";
  description: string;
  query: ActiveQueryDescriptor;
}

export const QUICK_PRESETS: QuickPreset[] = [
  {
    id: "mtor",
    chipLabel: "MTOR",
    modeTag: "A",
    description: "CRISPRi MTOR phenocopy screen in k562_aligned (Sirolimus #1, τ=93.1)",
    query: {
      kind: "mode_a",
      label: "MTOR",
      subtitle: "Mode A · CRISPRi Phenocopy",
      context_id: "k562_aligned",
      gene_symbol: "MTOR",
      direction: "mimic",
    },
  },
  {
    id: "psmb5",
    chipLabel: "PSMB5",
    modeTag: "A",
    description: "Proteasome CRISPRi screen — toggle Safe only to watch Bortezomib attenuate & Carfilzomib rise",
    query: {
      kind: "mode_a",
      label: "PSMB5",
      subtitle: "Mode A · Proteasome Guardrail Showcase",
      context_id: "k562_aligned",
      gene_symbol: "PSMB5",
      direction: "mimic",
    },
  },
  {
    id: "aml",
    chipLabel: "AML GSE9476",
    modeTag: "B",
    description: "Human Acute Myeloid Leukemia (CREEDS dz:783 · GSE9476) signature reversal in k562_aligned",
    query: {
      kind: "mode_b",
      label: "AML · GSE9476",
      subtitle: "Mode B · Myeloid Disease Reversal",
      context_id: "k562_aligned",
      cohort_id: "aml",
      direction: "reverse",
      include_cross_lineage_check: true,
    },
  },
  {
    id: "melanoma",
    chipLabel: "Melanoma GSE3189",
    modeTag: "B",
    description: "Human Melanoma (CREEDS dz:117 · GSE3189) signature reversal in tahoe_solid",
    query: {
      kind: "mode_b",
      label: "Melanoma · GSE3189",
      subtitle: "Mode B · Solid-Tumor Reversal",
      context_id: "tahoe_solid",
      cohort_id: "melanoma",
      direction: "reverse",
      include_cross_lineage_check: true,
    },
  },
  {
    id: "gpnmb_up",
    chipLabel: "GPNMB ↑",
    modeTag: "C",
    description: "CAR-T / ADC surface-antigen upregulation in tahoe_solid (3D Decision Cube)",
    query: {
      kind: "mode_c",
      label: "GPNMB ↑",
      subtitle: "Mode C · Target Upregulation Cube",
      context_id: "tahoe_solid",
      target_genes: ["GPNMB"],
      direction: "up",
      min_specificity: null,
    },
  },
  {
    id: "gpnmb_down",
    chipLabel: "GPNMB ↓",
    modeTag: "C",
    description: "Basal-zero soft-clamp demonstration in tahoe_solid (0/2,763 negative LFCs)",
    query: {
      kind: "mode_c",
      label: "GPNMB ↓",
      subtitle: "Mode C · Basal-Zero Soft-Clamp Guard",
      context_id: "tahoe_solid",
      target_genes: ["GPNMB"],
      direction: "down",
      min_specificity: null,
    },
  },
  {
    id: "egfr_down",
    chipLabel: "EGFR ↓",
    modeTag: "C",
    description: "Expressed receptor downregulation in tahoe_solid (basal mean 0.8947)",
    query: {
      kind: "mode_c",
      label: "EGFR ↓",
      subtitle: "Mode C · Expressed Target Modulation",
      context_id: "tahoe_solid",
      target_genes: ["EGFR"],
      direction: "down",
      min_specificity: null,
    },
  },
];

export function buildCliSnippet(
  query: ActiveQueryDescriptor,
  safeOnly: boolean,
  maxPromiscuity: number | null,
): string {
  const safeFlag = safeOnly ? " --exclude-high-toxicity" : "";
  const promFlag =
    maxPromiscuity !== null ? ` --max-promiscuity ${maxPromiscuity.toFixed(2)}` : "";

  if (query.kind === "mode_a") {
    const targetFlag = query.gene_symbol
      ? `--gene ${query.gene_symbol}`
      : `--perturbation-id "${query.perturbation_id ?? ""}"`;
    return `phenocel search ${targetFlag} --context ${query.context_id} --direction ${query.direction} --top-k 25${safeFlag}${promFlag}`;
  }
  if (query.kind === "mode_b") {
    if (query.cohort_id) {
      return `# Reverse ${query.label} signature in ${query.context_id} (JSON/TSV signature file)\nphenocel reverse --signature-file <signature.json> --context ${query.context_id} --direction ${query.direction} --top-k 25${safeFlag}${promFlag}`;
    }
    const up = (query.up_genes ?? []).slice(0, 8).join(",");
    const down = (query.down_genes ?? []).slice(0, 8).join(",");
    return `phenocel reverse --up "${up}" --down "${down}" --context ${query.context_id} --direction ${query.direction} --top-k 25${safeFlag}${promFlag}`;
  }
  const genes = query.target_genes.map((g) => `--gene ${g}`).join(" ");
  return `phenocel target ${genes} --direction ${query.direction} --context ${query.context_id} --top-k 25${safeFlag}${promFlag}`;
}

export function buildPythonSnippet(
  query: ActiveQueryDescriptor,
  candidate: MatchResult | null,
  safeOnly: boolean,
): string {
  const safeArg = safeOnly ? ", exclude_high_toxicity=True" : "";
  if (query.kind === "mode_a") {
    const targetArg = query.gene_symbol
      ? `gene_symbol="${query.gene_symbol}"`
      : `perturbation_id="${query.perturbation_id ?? ""}"`;
    return [
      "from phenocel.mcp.service import PhenoCelService",
      "",
      "svc = PhenoCelService()",
      `resp = svc.search_phenocopies(${targetArg}, context_id="${query.context_id}", direction="${query.direction}"${safeArg})`,
      candidate
        ? `print(resp.results[0].name, resp.results[0].tau_score, resp.provenance.model_id)  # e.g. ${candidate.name}`
        : "print([(r.name, round(r.tau_score, 2)) for r in resp.results[:5]])",
    ].join("\n");
  }
  if (query.kind === "mode_b") {
    return [
      "from phenocel.mcp.service import PhenoCelService",
      "",
      "svc = PhenoCelService()",
      `resp = svc.reverse_disease_signature(up_genes=up_genes, down_genes=down_genes, context_id="${query.context_id}"${safeArg})`,
      "print([(r.name, round(r.tau_score, 2), r.toxicity_alert.severity) for r in resp.results[:5]])",
    ].join("\n");
  }
  const genesLit = JSON.stringify(query.target_genes);
  return [
    "from phenocel.mcp.service import PhenoCelService",
    "",
    "svc = PhenoCelService()",
    `resp = svc.find_target_modulators(${genesLit}, direction="${query.direction}", context_id="${query.context_id}"${safeArg})`,
    "print(resp.target_basal_summaries)",
    "print([(r.name, r.target_specificity_score) for r in resp.results[:5]])",
  ].join("\n");
}

export function buildMcpConfigSnippet(
  query: ActiveQueryDescriptor,
  candidate: MatchResult | null,
): string {
  const drugName = candidate?.name ?? "<candidate_name>";
  const mcpJson = JSON.stringify(
    {
      mcpServers: {
        phenocel: {
          command: "phenocel-mcp",
          args: ["--transport", "stdio"],
        },
        biomcp: {
          command: "uvx",
          args: ["--from", "biomcp-python==0.7.3", "biomcp", "run"],
        },
      },
    },
    null,
    2,
  );

  const followUp =
    query.kind === "mode_a"
      ? `# Composable agent chain (phenocel-mcp + BioMCP):
# 1. phenocel:search_phenocopies(gene_symbol="${query.gene_symbol ?? "MTOR"}", context_id="${query.context_id}", exclude_high_toxicity=True)
# 2. phenocel:explain_match(candidate_id="${drugName}", gene_symbol="${query.gene_symbol ?? "MTOR"}", context_id="${query.context_id}", enrichment_provider="enrichr", include_literature=True)
# 3. biomcp:think(thought="Validate ${drugName} trials & safety", thoughtNumber=1, totalThoughts=1, nextThoughtNeeded=False)
# 4. biomcp:drug_getter(drug_id_or_name="${drugName}") & biomcp:trial_searcher(interventions=["${drugName}"])`
      : query.kind === "mode_b"
        ? `# Composable agent chain (phenocel-mcp + BioMCP):
# 1. phenocel:reverse_disease_signature(up_genes=..., down_genes=..., context_id="${query.context_id}", exclude_high_toxicity=True)
# 2. phenocel:explain_match(candidate_id="${drugName}", up_genes=..., down_genes=..., context_id="${query.context_id}", include_literature=True)
# 3. biomcp:think(thought="Check FDA labels & trials for ${drugName}", thoughtNumber=1, totalThoughts=1, nextThoughtNeeded=False)
# 4. biomcp:openfda_adverse_searcher(drug="${drugName}", limit=5) & biomcp:trial_searcher(interventions=["${drugName}"])`
        : `# Composable agent chain (phenocel-mcp + BioMCP):
# 1. phenocel:find_target_modulators(target_genes=${JSON.stringify(query.target_genes)}, direction="${query.direction}", context_id="${query.context_id}", exclude_high_toxicity=True)
# 2. biomcp:think(thought="Inspect ${query.target_genes[0] ?? "GPNMB"} biology & ${drugName} approvals", thoughtNumber=1, totalThoughts=1, nextThoughtNeeded=False)
# 3. biomcp:gene_getter(gene_id_or_symbol="${query.target_genes[0] ?? "GPNMB"}") & biomcp:openfda_approval_searcher(drug="${drugName}", limit=3)`;

  return `${mcpJson}\n\n${followUp}`;
}

export function formatNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

export function formatPct(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(digits)}%`;
}

export function getModalityCenteringNote(
  params?: Record<string, unknown>,
): string | null {
  const mode = params?.modality_centering;
  if (mode === "intra_modality_centered") {
    return "Intra-modality centered UMAP-3D (visual orientation; τ computed in full 18,127-gene dual space)";
  }
  if (typeof mode === "string" && mode.trim()) {
    return `Projection centering: ${mode}`;
  }
  return null;
}
