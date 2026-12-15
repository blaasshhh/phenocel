# PhenoCel — Arquitectura del Sistema y Diseño Técnico (`v0.2`)

> **Propiedad del documento:** Define el **CÓMO** de **PhenoCel `v0.2`** (*Experimental-First, Virtual-Cell-Extended*): principios arquitectónicos, Formato Pack `v2` (`mmap` + Parquet + Regla de Tara), DAG de módulos, contratos Pydantic v2, MCP v2 endurecido, `Agent Plugins 1.0`, aislamiento del plugin Capa 3 (`CellGemma`), frontera de congelación de `app/` e infraestructura Modal. *(La arquitectura congelada de `v0.1.0` se conserva en el tag git `v0.1.0` / `acd7ff3`.)*
>
> **Documentos relacionados (sin solapamiento):** [`DESIGN_DECISIONS_v0.2.md`](./DESIGN_DECISIONS_v0.2.md) (`ADR-001`–`ADR-008`) · [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md) (`WHAT/WHY`) · [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md) (`SCIENCE/MATH`) · [`DEVELOPMENT_PLAN.md`](./DEVELOPMENT_PLAN.md) (`WHEN/GATES`).

---

## 1. Principios Arquitectónicos (`v0.2`)

1. **Zero-PyTorch Core & Cero Bases Vectoriales (Puntos Dulces Operativos, `ADR-002`):**
   - El paquete base (`pip install phenocel`) mantiene **8 dependencias CPU ligeras** (`numpy`, `scipy`, `pyarrow`, `pydantic>=2`, `safetensors`, `httpx`, `huggingface-hub`, `typer`). **Prohibido** añadir `torch`, `transformers`, `duckdb`, `scanpy`, `anndata`, `pandas`, Docker, Qdrant o Milvus al core.
   - Se sustituyen los dogmas `v0.1` (`<10 ms`, `<150 MB` RAM fija) por **packs modulares en disco (`100–600 MB` c/u)** leídos bajo demanda vía **`numpy.memmap` + `pyarrow` Parquet**, operando en **`<1 s`** (estándar) y **`2–10 s`** (análisis profundos multi-línea/funcionales) en un portátil CPU de `16 GB`.
2. **Modelo de 3 Capas de Evidencia + Licencias Estrictas en 3 Niveles (`ADR-001`, `ADR-004`):**
   - Todo pack, predictor y salida tipifica explícitamente `EvidenceTier` (`experimental_direct` | `statistical_transfer_cpu` | `virtual_cell_gpu`) y `LicenseTier` (`commercial_safe` | `local_import_only` | `academic_nc`).
   - Las descargas automáticas y metadatos por defecto son estrictamente `commercial_safe`; `academic_nc` exige `--allow-non-commercial` explícito.
3. **Regla de Tara en Datos, Memoria y API (`ADR-003`):**
   - **Nunca confundir `'not_measured'` (`NaN` / máscara booleana / `None`) con `0.0` (medido sin cambio).**
   - **`list_packs` explícito y cero sustitución silenciosa:** ningún componente puede caer silenciosamente a otro pack, tejido, dosis o nivel de evidencia ante falta de cobertura.
4. **Privacidad *Air-Gapped* por Defecto y MCP Endurecido (`ADR-007`):**
   - Cero tráfico HTTP saliente por defecto (`enrichment_provider="offline"` sobre `phenocel.functional`); cero fugas de `300K` tokens en MCP (handles `artifact_id`); cero *path traversal* en `export_report` (*sandbox* estricto); cero bloqueo del *event loop* `asyncio`.
5. **Aislamiento de Plugins de Predicción y Congelación de `app/` (`ADR-006`, `ADR-008`):**
   - `PerturbationPredictor` desacopla cualquier modelo predictivo (`CellGemma` en `v0.2`, `Rhaister` en `v0.3`) del motor de packs y scoring.
   - `app/` (`PhenoCel Spatial Atlas`) permanece congelado en el repositorio (`frozen-v0.1`, fuera del CI y evolución `v0.2`).

---

## 2. Diagrama de Arquitectura (`v0.2` — Flujo de Datos en Tiempo de Ejecución)

> *Nota:* Las flechas del diagrama muestran el **flujo de datos en tiempo de ejecución** orquestado por `phenocel.sdk`; el grafo estricto de importaciones entre módulos Python (DAG) se rige por la Sección 4 (`packs` nunca importa `io`, `functional` ni `scoring`).

```mermaid
flowchart TD
    subgraph INGEST ["ETL Offline / Local Pack Builders (CPU)"]
        ATL["Atlas Comerciales Limpios (Tahoe pdex/PyDESeq2, Replogle K562/RPE1, EmeraldBay, Open Targets, DepMap/PRISM)"]
        LINCS["phenocel pack import lincs (GEO local -> local_import_only)"]
        BYO["phenocel pack build (Tablas DE cell-eval2 / DESeq2 / .h5ad privados)"]
        ATL --> PACK_FMT
        LINCS --> PACK_FMT
        BYO --> PACK_FMT
    end

    subgraph LOCAL ["Almacenamiento Local (~/.cache/phenocel/)"]
        PACK_FMT[("Packs Modulares v2 (mmap float16/32 + Parquet + NaN/mask Tara + SHA-256)")]
        ART_CACHE[("Session Artifact Store (handles acotados LRU para MCP)")]
        INF_DB[("SQLite Inference Cache (Capa 3 opcional, Windows-safe DELETE)")]
    end

    subgraph CORE ["Nucleo src/phenocel/ (Zero-PyTorch, Air-Gapped por defecto)"]
        SCHEMAS["schemas (Pydantic v2: EvidenceTier, LicenseTier, ConfidenceStatus, MeasurementStatus)"]
        IDS["ids (Puente offline HGNC / alias / Ensembl / UniProt / Entrez)"]
        IO["io (DESeq2 / edgeR / scanpy / cell-eval2 / lazy h5py .h5ad)"]
        PACKS["packs (PackRegistry dinamico, PackStore mmap + LRU, PackBuilder, list_packs)"]
        FUNC["functional (ULM / WMean puro NumPy + vias commercial_safe offline)"]
        SCORE["scoring (WXSum/WXCos enmascarado Tara + consenso multi-linea + tau/BH-FDR + scaffold + viabilidad/Szalai + Modo C + Abstain)"]
        SDK["sdk (import phenocel as pc -> .to_dataframe())"]
        REPORTS["reports (HTML modular autocontenido ~500 LOC, stdlib puro)"]
        ENRICH["enrichment (OPT-IN explicito: Enrichr / g:Profiler / Europe PMC)"]
    end

    subgraph PLUGINS ["Plugins de Prediccion (PerturbationPredictor)"]
        L2["Capa 2: Rhaister CPU (slot v0.3 tras V3-Gate-G)"]
        L3["Capa 3: CellGemma Apache-2.0 (PromptBuilder + Stage 2 NumPy + RemoteHTTP / LocalGPU)"]
    end

    subgraph SURFACES ["Superficies Humanas y Agentes"]
        CLI["CLI (phenocel --json / pack / search / reverse / target / explain)"]
        MCP["phenocel-mcp v2 (FastMCP: list_packs + 6 tools, handles, sandbox, asyncio.to_thread)"]
        SKILL["Agent Plugins 1.0 (skills/phenocel/SKILL.md + .mcp.json)"]
        FROZEN["app/ (frozen-v0.1, HF Space en phenocel==0.1.0, desacoplado)"]
    end

    subgraph EXT ["Ecosistema Composable Externo (Sin Redistribucion NC)"]
        BIOMCP["BioMCP (ClinicalTrials, OpenFDA, PubTator3)"]
        AFK["AlphaFold Kinome (API REST externa CC BY-NC 4.0: solo Ser/Thr via UniProt)"]
        HUBS["Biomni / ToolUniverse / Agent Harnesses"]
    end

    PACK_FMT --> PACKS
    IDS --> PACKS
    IDS --> IO
    PACKS --> SCORE
    IO --> SCORE
    FUNC --> SCORE
    PACKS --> SDK
    IO --> SDK
    SCORE --> SDK
    FUNC --> SDK
    REPORTS --> SDK
    ENRICH -. "Opt-in" .-> SDK
    L3 -. "Opt-in + INF_DB" .-> SDK
    L2 -. "v0.3" .-> SDK
    SDK --> CLI
    SDK --> MCP
    MCP <--> ART_CACHE
    SKILL --> CLI
    SKILL --> MCP
    MCP <--> BIOMCP
    MCP -. "Receta externa UniProt (Ser/Thr)" .-> AFK
    MCP <--> HUBS
```

---

## 3. Contratos de Datos y Formato Pack `v2`

### 3.1 Esquemas Canónicos (`phenocel.schemas`, Pydantic v2)

Todos los modelos usan `ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)`. Los valores no medidos se representan estrictamente con campos explícitos `None` + `MeasurementStatus` (nunca `0.0` ni `NaN` sin serializar en JSON). Durante la transición `V2-S1`–`V2-S5` (mientras coexisten los módulos `v0.1` no migrados), los contratos con colisión de nombre frente a `v0.1` usan el sufijo explícito `*V2` (`PerturbationSpecV2`, `ProvenanceBlockV2`, `MatchResultV2`, `TargetBasalSummaryV2`, `ScreeningResponseV2`, `ExplainMatchResponseV2`, `ExportReportResponseV2`) para mantener `mypy --strict` y la suite `v0.1` al 100% en verde sin debilitar la estrictez `v0.2` (como prohibir `provenance` por fila o exigir `results == []` bajo `confidence.status == "abstain"` salvo `allow_low_signal=True`):

| Esquema | Responsabilidad y campos clave (`v0.2`) |
| :--- | :--- |
| **`EvidenceTier`** | `Literal["experimental_direct", "statistical_transfer_cpu", "virtual_cell_gpu"]`. |
| **`LicenseTier`** | `Literal["commercial_safe", "local_import_only", "academic_nc"]`. |
| **`MeasurementStatus`** | `Literal["measured", "not_measured"]` — pilar de la **Regla de Tara** en basales, viabilidad, cobertura de genes y líneas. |
| **`ConfidenceStatus`** | `Literal["high", "moderate", "low", "abstain"]`. |
| **`QueryConfidence`** | `status: ConfidenceStatus`, `reasons: list[str]` (`low_gene_overlap`, `low_dynamic_range`, `below_null_floor`, `target_unexpressed`, `target_not_measured`, `few_lines_measured`, `domain_weak_neuro_cardio`), `advisory_note: str`. |
| **`PackSummary`** | Devuelto por `list_packs`: `pack_id`, `version`, `evidence_tier`, `license_tier`, `upstream_license`, `attribution`, `n_perturbations`, `n_genes`, `cell_lines`, `doses_um`, `layers_available`, `installed_locally: bool`, `disk_mb`, `manifest_sha256`. |
| **`ProvenanceBlock`** | Emitido **una sola vez en la raíz** de cada respuesta (eliminando la duplicación `26×` de `v0.1`): `pack_id`, `pack_version`, `evidence_tier`, `license_tier`, `upstream_license`, `cell_lines_scope`, `dose_um`, `predictor_id` (si Capa 2/3), `quantization` + `precision_warning` (si aplica), `domain_status`, `scoring_method`, `indication_context`, `air_gapped: bool`, `timestamp_utc`, `research_use_only_notice`. |
| **`ViabilityAssessment`** | `viability_status: MeasurementStatus`, `experimental_source` (`emeraldbay_5d` \| `depmap_prism` \| `None`), `viability_score: float \| None`, `selectivity_index: float \| None`, `szalai_acute_stress_z: float \| None`, `szalai_prolif_arrest_z: float \| None`, `severity: Literal["none", "moderate", "high", "not_measured"]`, `indication_context`, `advisory_note`. |
| **`MultiLineConsensus`** | `n_lines_measured: int`, `n_lines_supporting: int`, `support_fraction: float \| None` (`None` si `n_lines_measured == 0`), `sign_agreement: float \| None`, `organ_scope: str`. |
| **`MatchResult`** | `perturbation_id`, `name`, `modality`, `evidence_tier`, `dose_um`, `tau_score`, `raw_score`, `fdr_bh`, `promiscuity_score`, `consensus: MultiLineConsensus \| None`, `viability: ViabilityAssessment`, `target_specificity_score`, `scaffold_cluster_id`, `cluster_size`, `moa`, `clinical_phase`, `known_targets` (HGNC), `known_target_uniprot_ids` + `known_target_kinase_families` (habilitador y guarda Ser/Thr directa para `AlphaFold Kinome`), `smiles_canonical`, `inchikey`, `n_genes_measured`, `matched_genes_up`, `matched_genes_down`, `aggravated_genes_up`, `aggravated_genes_down`. *(Sin `ProvenanceBlock` redundante por fila.)* |
| **`TargetBasalSummary`** | Modo C: `gene`, `uniprot_id`, `kinase_family`, `desired_direction`, `basal_status: MeasurementStatus`, `basal_mean_expr: float \| None`, `basal_expressed_frac: float \| None`, `n_catalog_measured`, `lfc_min`, `lfc_max`, `low_dynamic_range_alert: bool`, `mrna_vs_enzymatic_notice: str`. |
| **`ArtifactHandle`** | Handle compacto devuelto por `simulate_perturbation` y consumido por `export_report`/`explain_match`: `artifact_id`, `kind`, `n_genes_measured`, `top_up`, `top_down`, `expires_policy`, `evidence_tier`. |
| **`ScreeningResponse`** / **`SimulationSummaryResponse`** / **`ExplainMatchResponse`** / **`ExportReportResponse`** | Sobres raíz con `provenance: ProvenanceBlock` único, `confidence: QueryConfidence`, `id_mapping_report` (genes mapeados/alias/ambiguos/no medidos), `functional_pathways` (offline por defecto), `artifact_id` opcional y aviso RUO obligatorio. |

### 3.2 Formato en Disco `Pack v2` (`<pack_root>/<pack_id>/<version>/`)

Sustituye los 2 contextos rígidos de `v0.1` por un formato modular extensible por capas, diseñado para `100–600 MB` por pack leídos vía `mmap`:

| Archivo | Formato y contrato exacto (`Pack v2`) | Obligatorio | Rol |
| :--- | :--- | :---: | :--- |
| `manifest.json` | JSON UTF-8 (`schema_version="2.0"`, `pack_id`, `version`, `evidence_tier`, `license_tier`, `upstream_license`, `attribution`, `cell_lines`, `doses_um`, `layers_available`, `missing_encoding="ieee754_nan_not_measured"`, `sanitized_nonfinite_audit`, `szalai_panel`, `null_config`, `file_sizes_bytes`, `sha256_map`, `created_at_utc`) | Sí | Integridad SHA-256, licencias, capacidades y contrato Tara |
| `gene_metadata.parquet` | Parquet ZSTD alineado `0..G-1`: `col_idx`, `hgnc_symbol`, `ensembl_id`, `uniprot_ids` (`list[str]`), `entrez_id`, `aliases` (`list[str]`), `kinase_family` (`ser_thr` \| `tyrosine` \| `atypical` \| `non_kinase` — habilita guarda rápida para la receta `AlphaFold Kinome`) | Sí | Puente offline de IDs y handoff `UniProt` hacia AFK / BioMCP |
| `metadata.parquet` | Parquet ZSTD alineado `0..M-1`: `row_index`, `perturbation_id`, `name`, `modality`, `dose_um`, `cell_line_scope`, `smiles_canonical`, `inchikey`, `murcko_scaffold`, `scaffold_cluster_id`, `moa`, `clinical_phase`, `known_targets`, `metadata_source` (`open_targets`/`tahoe`/`fda_orange_book`), `n_genes_measured`, `n_lines_measured`, `promiscuity_score`, `szalai_acute_stress_z`, `szalai_prolif_arrest_z`, `l2_offtarget_norm` | Sí | Filtrado, licencias limpias, colapso *scaffold* y guardrails |
| `basal_expr.npz` | `basal_mean` (`float16`), `basal_expressed_frac` (`float16`), `basal_measured_mask` (`bool`, `42–60 KB`) | Sí | Modo C con distinción estricta `not_measured` vs `0.0` |
| `layers/gene_de.npy` | `np.ndarray` `(M, G)` `float16`/`float32` cargado vía **`np.load(..., mmap_mode="r")`**; **celdas no medidas = `NaN`** (Regla de Tara; nunca `0.0`) | Sí | Capa primaria continua (`log2FC` / Z-robusto enmascarado) |
| `layers/cell_line_stats.npz` | Tensor o vista dispersa/compacta por línea celular (`line_id`, matriz `(M_line, G_summary)` o bloques por línea en `mmap`) + máscara `drug_line_measured` | Opcional (Sí en `Tahoe`/`EmeraldBay`) | Consenso multi-línea real (`n_lines_measured` vs `n_lines_supporting`) |
| `layers/pathway_activity.npy` | `np.ndarray` `(M, P)` `float16` precomputado con `ULM`/`WMean` sobre colecciones `commercial_safe` (`NaN` si `< min_genes`) | Opcional | Matching/explicación instantánea 100% offline en espacio funcional |
| `layers/phenotype_viability.parquet` | Viabilidad experimental real (`EmeraldBay` 5d / `DepMap PRISM`), con `viability_status` (`measured` \| `not_measured`), `viability_score`, `selectivity_index` | Opcional | Separación de selectividad por *driver* vs pan-citotoxicidad |
| `null_distributions.npz` | Distribuciones empíricas mono-modalidad (`Q = 301`, Hazen `float32`, `theta95`, `promiscuity`) | Sí | Calibración $\tau$ y `p_emp` / `fdr_bh` |
| `layers/stage1_ranks.npz` | CSR `float32` heredado (solo para packs `CellGemma` / adaptador lectura `v0.1`) | Opcional (Legacy) | Retrocompatibilidad con índices `v0.1` |

- **Adaptador de compatibilidad `v0.1`:** `PackStore` lee directorios `v0.1` (`tahoe_solid`, `k562_aligned`) sin modificar sus archivos congelados, inyectando automáticamente `evidence_tier="virtual_cell_gpu"`, `license_tier="academic_nc"` y `basal_status="not_measured"` (salvo que exista `basal_expr.npz`).

---

## 4. Fronteras Estrictas de Módulos (DAG `v0.2`)

Ningún módulo de capa inferior puede importar capas superiores, y ningún módulo del core importa `torch`, `transformers`, `duckdb`, `scanpy`, `anndata` o `pandas` a nivel superior:

| Módulo (`src/phenocel/`) | Puede importar internamente | Dependencias externas permitidas | Prohibiciones estrictas |
| :--- | :--- | :--- | :--- |
| `phenocel.schemas` | *(ninguno)* | `pydantic>=2`, stdlib | Cero I/O, cero NumPy pesado, cero `torch` |
| `phenocel.ids` | `schemas` | `pyarrow` / stdlib (`gzip`/`json` tabla HGNC/Ensembl/UniProt/Entrez embebida) | Cero red en tiempo de consulta |
| `phenocel.packs` | `schemas`, `ids` | `numpy`, `scipy`, `pyarrow`, `huggingface_hub` (*lazy* en descarga), `httpx` (*lazy* en `import lincs`) | Nunca importa `predictors`, `scoring`, `mcp`, `torch`; **cero sustitución silenciosa de packs** |
| `phenocel.io` | `schemas`, `ids` | stdlib (`csv`, `gzip`), `numpy`, `pyarrow`, `h5py` (**estrictamente lazy**, extra `[io]`) | Nunca importa `scanpy`, `anndata`, `pandas` en top-level; devuelve `LoadedSignature` / `LoadedDETable` / `LoadedH5AD` con `NaN` = `not_measured` (Regla de Tara) |
| `phenocel.functional` | `schemas` | `numpy`, `scipy` | Cero red; solo colecciones con licencia auditada |
| `phenocel.scoring` | `schemas`, `functional` | `numpy`, `scipy` (recibe packs vía `Protocol` estructural) | Nunca importa `packs`, `predictors`, `enrichment`, `mcp`, `torch`; **obedece `not_measured != 0.0`** |
| `phenocel.predictors` | `schemas` | `numpy`, `safetensors`, `httpx`, `sqlite3` (`torch`/`transformers`/`bitsandbytes` **solo lazy** en `predictors/cellgemma/local_hf.py`) | Nunca mezclar con Capa 1 sin `EvidenceTier="virtual_cell_gpu"` |
| `phenocel.enrichment` | `schemas` | `httpx`, `sqlite3` (Windows-safe `DELETE`, **estrictamente opt-in**) | Nunca se invoca por defecto (*air-gapped*); nunca reimplementa BioMCP ni redistribuye datos `CC BY-NC` |
| `phenocel.reports` | `schemas` | stdlib Python puro (~`500` LOC modular) | Cero Jinja2, cero red, cero `innerHTML`, cero `torch` |
| `phenocel.sdk` | Todas las capas core anteriores | `pandas` (**solo lazy** dentro de `.to_dataframe()`) | Nunca importa `fastmcp` ni `typer` |
| `phenocel.mcp` / `phenocel.cli` | `sdk` y capas anteriores | `fastmcp` (*lazy*, `[mcp]`), `typer` | Únicas capas de transporte/CLI |

---

## 5. Diseño de Capas Clave de `v0.2`

### 5.1 `phenocel.packs` — Registro Dinámico, `PackStore` Acotado y Constructores Locales

- **`PackRegistry`:** descubre packs instalados en `$PHENOCEL_PACK_ROOT` / `~/.cache/phenocel/packs/` + catálogo oficial remoto (`DEFAULT_INDEX_REPO_ID="blaasshhh/phenocel-indices"`, con anclas `PINNED_MANIFEST_SHA256` por versión `v0.2`), filtrando por defecto exclusivamente `license_tier == "commercial_safe"` salvo `allow_non_commercial=True`.
- **`PackStore`:** carga `layers/gene_de.npy` en `mmap_mode="r"` (con cierre idempotente `_mmap.close()` en Windows), mantiene una **caché LRU acotada** (`functools.lru_cache` o `OrderedDict` con tope configurable de entradas/MB, corrigiendo el crecimiento sin límite de `v0.1`) y expone vistas enmascaradas `NaN`/`measured_mask`.
- **`PackBuilder` (`phenocel.packs.builder`):** escritor estructural de Pack v2 que mantiene estrictamente el DAG (`schemas`, `ids` únicamente — **cero import de `io`, `functional` o `scoring`**). Recibe tablas DE ya parseadas/normalizadas (pasadas desde `phenocel.io` vía `phenocel.sdk` / `cli.py`), resuelve IDs con `phenocel.ids`, preserva `NaN` para `not_measured`, serializa `basal_expr.npz`, `layers/gene_de.npy` y `manifest.json` con SHA-256, y expone **hooks `Protocol`/callables inyectables** (`szalai_hook`, `null_builder_hook`, `pathway_activity_hook`) que `phenocel.sdk` conecta a `phenocel.scoring` y `phenocel.functional` a partir de `V2-S4`/`V2-S6` sin duplicar ninguna ecuación matemática dentro de `packs/`.
- **`lincs_importer` (`phenocel pack import lincs`):** descarga bajo demanda del usuario los ficheros públicos de GEO (`GSE92742`/`GSE70138`) y los compila en local a un Pack v2 marcado `license_tier="local_import_only"`, sin que PhenoCel aloje ni redistribuya bundles de CLUE.

### 5.2 `phenocel.predictors` — Protocolo Agnóstico y Aislamiento de Capa 3 (`CellGemma`)

Reemplaza el antiguo `InferenceBackend.generate_stage1() -> list[str]` (acoplado a tokens textuales de Gemma 4) por un protocolo genérico:

```python
class PerturbationPredictor(Protocol):
    predictor_id: str
    evidence_tier: EvidenceTier  # "statistical_transfer_cpu" | "virtual_cell_gpu"
    license_tier: LicenseTier
    async def predict(self, request: PredictionRequest) -> PredictionArtifact: ...
```

- **`predictors/cellgemma/` (Plugin #1 `Apache-2.0` en `v0.2`):** encapsula `PromptBuilder`, `NumPyExpressionDecoder` (`12.1 KB`, `<1e-5` paridad), `InferenceCache` (SQLite `DELETE`), `RemoteHTTPBackend` (Modal) y `LocalTransformersBackend` (lazy `torch`/`transformers` + `BNB_SKIP_MODULES` Gate 5), devolviendo un `PredictionArtifact` compatible con el mismo motor de scoring y caché de handles.
- **`predictors/rhaister/` (Slot arquitectónico `v0.3`):** reservado para transferencia estadística CPU (`EvidenceTier="statistical_transfer_cpu"`, `Apache-2.0`), habilitable tras `V3-Gate-G` sin modificar `schemas`, `scoring` ni `mcp`.

### 5.3 `phenocel.mcp` — Servidor MCP v2 Endurecido (`phenocel-mcp`)

Corrige los 6 fallos de seguridad, tokens y rendimiento auditados en `v0.1.0`:

1. **Sin bomba de ventana de contexto (`simulate_perturbation`):** implementado en `src/phenocel/mcp/server_v2.py` + `src/phenocel/mcp/artifacts.py`, devuelve `SimulationSummaryResponse` (`<= 4 KB`, top-25 genes `up`/`down`, guardrails, `EvidenceTier`, `domain_status`) + **`artifact_id`** guardado en `SessionArtifactStore` (LRU *thread-safe* acotado en memoria, máx. `32` artefactos por defecto, `session_lru_32`). Los vectores completos de `19,720` genes jamás se serializan al LLM; si un agente quiere buscar, explicar en $O(1)$ o exportar el resultado, pasa el `artifact_id`.
2. **Sin *path traversal* en `export_report`:** acepta `artifact_id` (o resumen compacto validado) y un `filename_slug` opcional (validado `^[a-zA-Z0-9._-]{1,80}\.html$`), resolviendo la ruta **estrictamente dentro de `PHENOCEL_REPORT_DIR`** (por defecto `~/.cache/phenocel/reports/`) tras `Path.resolve().is_relative_to(sandbox_root)` y rechazando cualquier `..`, enlace simbólico externo o ruta absoluta arbitraria.
3. **Presupuesto de tokens mínimo:** `ProvenanceBlock` se emite **solo una vez en la raíz** del sobre de respuesta (eliminando la duplicación `26×` de `v0.1`), con campos compactos y `list_packs` dedicado.
4. **Cero bloqueo de `asyncio`:** toda carga de packs (`PackStore.load`), descarga HF, parsing `.h5ad` y cómputo NumPy intenso corre dentro de `await asyncio.to_thread(...)`.
5. **`explain_match` en $O(1)$ para Modos A, B y C:** evalúa exclusivamente la fila del candidato seleccionado (sin puntuar las `M - 1` filas restantes), soporta **Modo C**, usa `enrichment_provider="offline"` por defecto (*air-gapped*) y reporta explícitamente `not_measured` donde corresponda.
6. **Recursos MCP (`phenocel://docs/*`):** exponen el contrato Tara (`not_measured != 0.0`, cero sustitución silenciosa), los umbrales de abstención y las recetas composables **`BioMCP`** + **`AlphaFold Kinome`** (flujo bidireccional `UniProt` estrictamente para las `372` Ser/Thr quinasas con aviso `CC BY-NC 4.0`).

### 5.4 Distribución Agéntica (`Agent Plugins 1.0` + `SKILL.md`)

En `V2-S7`, el repositorio incorpora el paquete consumible por clientes de agentes (separado de las skills internas de desarrollo en `.agents/skills/`):

```text
skills/phenocel/
├── SKILL.md                             # Flujo de trabajo conciso, comandos CLI/MCP y reglas de decisión
├── DECLARED-USE-CASE.md                 # Alcance real (Experimental-First + Capa 3 opt-in)
├── backtests.md                         # Evidencia 1:1 desde benchmarks/results_v0.2.json
├── references/
│   ├── honest-limits.md                 # Límites: mRNA≠TKI, monocultivo, dominio neuro/cardio, techo virtual cells
│   ├── thresholds.md                    # Regla de Tara, Abstain, consenso multi-línea, viabilidad/Szalai
│   └── alphafold-kinome-recipe.md       # Receta bidireccional UniProt (solo Ser/Thr, 0 TK, aviso CC BY-NC 4.0)
└── sample/
    └── ground-truth.yaml                # Casos de verificación rápida (incl. abstención y Tara)
```

Acompañado en la raíz del repositorio por `.mcp.json` y el manifiesto `Agent Plugins 1.0` (`plugin.json`, apuntando a `./skills/phenocel` y `./.mcp.json`, separado del plugin interno de desarrollo en `.agents/plugins/phenocel-team/plugin.json`) listo para instalación en 1 comando.

---

## 6. Topología Objetivo del Repositorio (`v0.2`) y Frontera `app/`

```text
phenocel/
├── pyproject.toml                   # Core 8 deps CPU (0 torch/duckdb/scanpy/pandas); extras [mcp],[io],[inference-local],[batch],[ui],[dev]
├── THIRD_PARTY_LICENSES.md          # Atribución completa y auditoría 3 niveles (creado en V2-S3)
├── .github/workflows/ci.yml         # pytest + ruff + mypy --strict + Zero-PyTorch wheel + biological sanity gates (V2-S1/V2-S4)
├── plugin.json                      # Manifiesto Agent Plugins 1.0 en raíz (V2-S7)
├── .mcp.json                        # Configuración MCP stdio portable en raíz (V2-S7)
├── skills/phenocel/                 # Skill pública instalable (Agent Plugins 1.0, V2-S7)
├── docs/
│   ├── DESIGN_DECISIONS_v0.2.md     # ADRs ADR-001..008
│   ├── FUNCTIONAL_SPEC.md           # PRD v0.2
│   ├── SCIENTIFIC_METHODOLOGY.md    # Ciencia y matemática v0.2
│   ├── ARCHITECTURE.md              # Este documento (HOW v0.2)
│   ├── DEVELOPMENT_PLAN.md          # Plan V2-S0..V2-S8 + roadmap v0.3-v1.0
│   ├── SESSION_LOG.md               # Bitácora viva compacta + Gates
│   ├── archive/                     # SESSION_LOG_v0.1.md, DEVELOPMENT_PLAN_v0.1.md
│   └── BENCHMARKS.md / MCP_AND_AGENTS.md  # Cara pública v0.1.0 (sin tocar hasta V2-S8)
├── src/phenocel/
│   ├── __init__.py                  # Re-exporta API ergonómica (import phenocel as pc; lazy)
│   ├── schemas.py                   # Modelos Pydantic v2 (EvidenceTier, LicenseTier, Tara, Confidence)
│   ├── ids/                         # Puente offline HGNC/alias/Ensembl/UniProt/Entrez + kinase_family
│   ├── io/                          # Lectores DESeq2/edgeR/limma/scanpy/cell-eval2 + lazy h5py .h5ad
│   ├── packs/                       # PackRegistry, PackStore (mmap+LRU), PackBuilder, lincs_importer, v01_compat
│   ├── functional/                  # ULM/WMean puro NumPy + colecciones commercial_safe offline
│   ├── scoring/                     # WXSum/WXCos enmascarado Tara, consenso, tau/BH-FDR, scaffold, viabilidad/Szalai, Modo C, Abstain
│   ├── predictors/                  # PerturbationPredictor protocol + cellgemma/ (Capa 3) + [v0.3 rhaister/]
│   ├── enrichment/                  # Conectores externos opt-in (air-gapped off por defecto)
│   ├── reports/                     # Generador HTML modular autocontenido (~500 LOC)
│   ├── sdk.py                       # Orquestación de alto nivel (.to_dataframe() lazy)
│   ├── mcp/                         # FastMCP v2 endurecido (artifacts.py, server_v2.py, resources.py, server.py: list_packs + 6 tools, handles, sandbox, asyncio.to_thread)
│   └── cli.py                       # Typer CLI (--json, pack, search, reverse, target, explain, simulate, export-report, serve-mcp)
├── scripts/                         # ETL CPU genoma completo, Gates (B3, F), benchmarks y Modal opcional
├── benchmarks/                      # Evidencia 1:1 (results_v0.1.json, v2_gates_*.json, futuro results_v0.2.json)
├── app/                             # CONGELADO (frozen-v0.1): HF Space en phenocel==0.1.0, excluido de v0.2 y del nuevo CI
└── tests/                           # unit/, integration/, sanity/ (biological sanity gates), fixtures/
```

---

## 7. Perfil de Extras (`pyproject.toml` objetivo `v0.2`) e Infraestructura Modal

- **Core (`pip install phenocel`):** `numpy`, `scipy`, `pyarrow`, `pydantic>=2`, `safetensors`, `httpx`, `huggingface-hub`, `typer` — **Zero-PyTorch, Zero-DuckDB, Zero-Vector-DB**.
- **`[io]`:** `h5py>=3.10` (lectura directa de `.h5ad` sin arrastrar `scanpy`/`anndata`/`numba`/`llvmlite`).
- **`[mcp]`:** `fastmcp` + transporte `streamable-http` (`uvicorn`/`starlette`).
- **`[inference-local]`:** `torch`, `transformers`, `accelerate`, `bitsandbytes>=0.45` (estrictamente para Plugin Capa 3 `CellGemma` en GPU local).
- **`[batch]`:** `modal`, `rdkit`, `datasets`, `tqdm` (ETL offline y micro-gates GPU como `V2-Gate-B3`).
- **`[ui]`:** congelado para compatibilidad de `app/` (`frozen-v0.1`).
- **`[dev]`:** `pytest`, `pytest-asyncio`, `ruff`, `mypy`, `respx`.

**Infraestructura Modal (acotada a Capa 3 y `V2-Gate-B3`):** en `v0.2` el grueso de la construcción de packs (`Tahoe` genoma completo, `Replogle`, `EmeraldBay`) corre en **CPU (`$0` GPU)**. Modal (`NVIDIA L40S`, Volume `phenocel-hf-cache`, `vllm==0.34.0`) queda acotado a `V2-Gate-B3` (`<= $0.50`) y al endpoint serverless opcional `scripts/serve_modal_endpoint.py` para usuarios que deseen simulación Capa 3 *on-demand* con `scaledown_window=60` (`0 €` en reposo).
