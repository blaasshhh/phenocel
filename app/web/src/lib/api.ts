import type {
  BenchmarksResponse,
  CatalogResponse,
  ContextId,
  ExplainRequest,
  ExplainResponse,
  ExportHtmlRequest,
  HealthResponse,
  ReverseRequest,
  ReverseResponse,
  SearchRequest,
  SearchResponse,
  TargetRequest,
  TargetResponse,
} from "../types/api";

const catalogCache = new Map<ContextId, CatalogResponse>();
let benchmarksCache: BenchmarksResponse | null = null;
const pubchemSdfCache = new Map<string, string>();

export const INCHIKEY_REGEX = /^[A-Z]{14}-[A-Z]{10}-[A-Z]$/;

async function apiRequest<T>(
  url: string,
  options?: RequestInit,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch(url, {
    ...options,
    signal,
    headers: {
      Accept: "application/json",
      ...(options?.body ? { "Content-Type": "application/json" } : {}),
      ...(options?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errJson = (await res.json()) as { detail?: unknown };
      if (typeof errJson.detail === "string") {
        detail = errJson.detail;
      } else if (Array.isArray(errJson.detail)) {
        detail = errJson.detail
          .map((item: { msg?: string }) => item.msg ?? JSON.stringify(item))
          .join("; ");
      }
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiRequest<HealthResponse>("/api/health", undefined, signal);
}

export async function fetchCatalog(
  contextId: ContextId,
  signal?: AbortSignal,
): Promise<CatalogResponse> {
  const cached = catalogCache.get(contextId);
  if (cached) return cached;
  const data = await apiRequest<CatalogResponse>(
    `/api/catalog/${encodeURIComponent(contextId)}`,
    undefined,
    signal,
  );
  catalogCache.set(contextId, data);
  return data;
}

export async function fetchBenchmarks(
  signal?: AbortSignal,
): Promise<BenchmarksResponse> {
  if (benchmarksCache) return benchmarksCache;
  const data = await apiRequest<BenchmarksResponse>(
    "/api/benchmarks",
    undefined,
    signal,
  );
  benchmarksCache = data;
  return data;
}

export function postSearch(
  body: SearchRequest,
  signal?: AbortSignal,
): Promise<SearchResponse> {
  return apiRequest<SearchResponse>(
    "/api/search",
    { method: "POST", body: JSON.stringify(body) },
    signal,
  );
}

export function postReverse(
  body: ReverseRequest,
  signal?: AbortSignal,
): Promise<ReverseResponse> {
  return apiRequest<ReverseResponse>(
    "/api/reverse",
    { method: "POST", body: JSON.stringify(body) },
    signal,
  );
}

export function postTarget(
  body: TargetRequest,
  signal?: AbortSignal,
): Promise<TargetResponse> {
  return apiRequest<TargetResponse>(
    "/api/target",
    { method: "POST", body: JSON.stringify(body) },
    signal,
  );
}

export function postExplain(
  body: ExplainRequest,
  signal?: AbortSignal,
): Promise<ExplainResponse> {
  return apiRequest<ExplainResponse>(
    "/api/explain",
    { method: "POST", body: JSON.stringify(body) },
    signal,
  );
}

export async function postExportHtml(body: ExportHtmlRequest): Promise<Blob> {
  const res = await fetch("/api/export-html", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/html",
    },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errJson = (await res.json()) as { detail?: string };
      if (typeof errJson.detail === "string") detail = errJson.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return await res.blob();
}

export async function fetchPubChem3DSdf(
  inchikey: string,
  signal?: AbortSignal,
): Promise<string> {
  const cleaned = inchikey.trim().toUpperCase();
  if (!INCHIKEY_REGEX.test(cleaned)) {
    throw new Error("Invalid InChIKey format — 3D PubChem lookup blocked.");
  }
  const cached = pubchemSdfCache.get(cleaned);
  if (cached) return cached;

  const url = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/${cleaned}/SDF?record_type=3d`;
  const res = await fetch(url, { signal, mode: "cors" });
  if (!res.ok) {
    throw new Error(
      res.status === 404
        ? "No 3D conformer record available on PubChem for this InChIKey."
        : `PubChem 3D request failed (HTTP ${res.status}).`,
    );
  }
  const sdf = await res.text();
  if (!sdf || sdf.length < 40) {
    throw new Error("PubChem returned an empty SDF record.");
  }
  pubchemSdfCache.set(cleaned, sdf);
  return sdf;
}

export function buildStringDbUrl(genes: string[]): string {
  const unique: string[] = [];
  const seen = new Set<string>();
  for (const g of genes) {
    const clean = g.trim().toUpperCase();
    if (!clean || seen.has(clean)) continue;
    seen.add(clean);
    unique.push(clean);
    if (unique.length >= 20) break;
  }
  const encoded = unique.map((g) => encodeURIComponent(g)).join("%0d");
  return `https://string-db.org/cgi/network?identifiers=${encoded}&species=9606&caller_identity=phenocel`;
}
