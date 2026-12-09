# PhenoCel — Arquitectura del Sistema y Diseño Técnico

> **Propiedad del documento:** Este documento define el **CÓMO** de PhenoCel: principios arquitectónicos, topología de software, contratos de datos, formatos de almacenamiento, fronteras de dependencias, infraestructura de cómputo y compuertas de decisión técnica abiertas.
>
> **Documentos relacionados (sin solapamiento):**
> - **Qué hace y para quién** (personas, modos de consulta, flujos UX): ver [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md).
> - **Fundamento bioinformático y validación estadística** (espacio dual, calibración $\tau$, controles biológicos, métricas PDS/DES): ver [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md).
> - **Hoja de ruta y plan de ejecución** (sprints, entregables por día, publicación): ver [`DEVELOPMENT_PLAN.md`](./DEVELOPMENT_PLAN.md).

---

## 1. Principios Arquitectónicos

PhenoCel se construye sobre el modelo fundacional abierto **`google/cellgemma-e4b`** (Apache 2.0, arquitectura `Gemma4ForCausalLM`, ~15.46 GB en `bfloat16` en 3 shards `safetensors`) y sus 13 decodificadores `ExpressionDecoder` específicos por dataset. La arquitectura del sistema se rige por tres invariantes de ingeniería no negociables.

### 1.1 Zero-GPU First (Core sin PyTorch)

La instalación base (`pip install phenocel`) **no requiere GPU, CUDA ni PyTorch (~2 GB)**. Esto se logra explotando la separación estructural de dos etapas de `google/cellgemma-e4b`:

- **Stage 1 (`CellGemma`):** genera una lista ordenada de genes diferencialmente expresados residuales (`+GENE` / `-GENE`) sobre ~19,881 genes codificantes humanos. Para el uso habitual (búsqueda inversa sobre índices precomputados) Stage 1 ya ha sido ejecutado offline; para simulación *on-demand* puede delegarse por HTTP a un servidor remoto.
- **Stage 2 (`ExpressionDecoder`):** cada decodificador bajo `decoders/<dataset>/` es un MLP diminuto (`input_dim=12`, `hidden_dims=[32, 32, 32]`, peso en disco **12.1 KB** en `model.safetensors`). PhenoCel implementa la pasada *forward* completa (`BatchNorm1d` en modo evaluación + 3 capas `Linear`/`ReLU` + `Linear(32, 1)` + *soft-clamp* exponencial) en **~25 líneas de NumPy puro**, leyendo los tensores directamente con `safetensors.numpy`.

Consecuencia directa: los modos **Zero-GPU Search** y **Remote HTTP / Modal Live Simulation** funcionan en cualquier portátil CPU en milisegundos de arranque y con huella mínima de dependencias. PyTorch y `transformers` quedan estrictamente confinados al extra opcional `[inference-local]`.

### 1.2 Zero Vector-DB Infrastructure

PhenoCel **no requiere bases de datos vectoriales externas** (sin Docker, Qdrant, Milvus ni Chroma). Para catálogos del orden de miles de perturbaciones ($M \sim 10^3\text{--}10^4$) sobre un vocabulario de genes acotado ($G \approx 18{,}127\text{--}19{,}720$):

- Los índices precomputados se distribuyen como artefactos estáticos versionados en **Hugging Face Datasets** y se cachean localmente en `~/.cache/phenocel/`.
- La representación en memoria combina metadatos columnares (`metadata.parquet`), matriz dispersa de pesos de rango (`stage1_ranks.npz` en `scipy.sparse.csr_matrix`), matriz densa de LFC en media precisión (`stage2_lfc.npy` en `float16`) y distribuciones nulas empíricas (`null_distributions.npz`).
- El presupuesto total en RAM se mantiene en **~80–150 MB por contexto**, permitiendo multiplicaciones matriz-vector exactas en NumPy/SciPy en **`<10 ms` por consulta** sin pérdida por índices aproximados (ANN).

### 1.3 Fronteras Estrictas de Dependencias y Extras de Empaquetado

El paquete `src/phenocel/` impone un grafo acíclico dirigido (DAG) estricto de importaciones. Ningún módulo de capa inferior puede importar capas superiores, y ningún módulo del core puede importar `torch` o `transformers` a nivel superior de módulo.

| Módulo | Puede importar internamente | Dependencias externas permitidas | Prohibiciones estrictas |
| :--- | :--- | :--- | :--- |
| `phenocel.schemas` | *(ninguno)* | `pydantic>=2`, stdlib | Cero I/O, cero NumPy pesado, cero `torch` |
| `phenocel.scoring` | `schemas` | `numpy`, `scipy` | Nunca importa `inference`, `index`, `enrichment`, `mcp`, `torch` |
| `phenocel.index` | `schemas` | `numpy`, `scipy`, `pyarrow`, `huggingface_hub` | Nunca importa `inference`, `mcp`, `torch` |
| `phenocel.inference` | `schemas` | `numpy`, `safetensors`, `httpx`, `sqlite3` *(y `torch`/`transformers` solo vía lazy import en `LocalTransformersBackend`)* | Prohibido importar `torch` en `__init__.py`, `PromptBuilder`, `NumPyExpressionDecoder` o `RemoteHTTPBackend` |
| `phenocel.enrichment` | `schemas` | `httpx`, `sqlite3`, lectura de metadatos locales | Nunca importa `inference`, `scoring`, `torch` |
| `phenocel.reports` | `schemas` | stdlib / motor de plantillas ligero autocontenido | Nunca importa `inference`, `torch` ni ejecuta red |
| `phenocel.mcp` / `phenocel.cli` | Todas las capas anteriores | `fastmcp` (en `[mcp]`), CLI ligero | Únicas capas que ensamblan flujos completos y manejan transporte/argumentos |

#### Perfil de Extras en `pyproject.toml`

| Extra | Instalación | Contenido técnico | Uso principal |
| :--- | :--- | :--- | :--- |
| *(Core)* | `pip install phenocel` | `numpy`, `scipy`, `pyarrow`, `pydantic>=2`, `safetensors`, `httpx`, `huggingface-hub`, CLI | Búsqueda Zero-GPU, scoring dual, Stage 2 NumPy, cliente HTTP remoto, reportes HTML |
| `[mcp]` | `pip install "phenocel[mcp]"` | `fastmcp`, servidor ASGI (`uvicorn`/`starlette` para `streamable-http`) | Servidor `phenocel-mcp` para agentes (Claude, Cursor, Biomni) |
| `[inference-local]` | `pip install "phenocel[inference-local]"` | `torch`, `transformers` (con soporte `Gemma4ForCausalLM`), `accelerate`, `bitsandbytes>=0.45` (`nf4`/`int8` validados en Gate 5 manteniendo embeddings y PLE en `bfloat16`) | Ejecución local de `google/cellgemma-e4b` en GPU propia |
| `[batch]` | `pip install "phenocel[batch]"` | `modal`, `rdkit`, `pandas`, `datasets`, `tqdm` | Pipelines offline de curación e indexación masiva en Modal |
| `[ui]` | `pip install "phenocel[ui]"` | `fastapi`, `uvicorn` *(backend HTTP fino para `app/api.py`; el bundle estático frontend se compila aparte en `app/web/` vía `Dockerfile` multi-stage)* | Ejecución local o en contenedor de `PhenoCel Spatial Atlas` (`app/`) sin contaminar el core Zero-PyTorch |
| `[dev]` | `pip install "phenocel[dev]"` | `pytest`, `pytest-asyncio`, `ruff`, `mypy`, `respx` | Tests, tipado estático, linting y mocks HTTP |

---

## 2. Diagrama de Arquitectura

El siguiente diagrama muestra los cuatro flujos principales del sistema: generación offline de índices en Modal, consulta local Zero-GPU, simulación en vivo (remota o local) y composición en el ecosistema MCP.

```mermaid
flowchart TD
    subgraph OFFLINE ["Flujo Offline: Construccion de Indices"]
        CAT["Curacion de Catalogos (Broad Hub + COSMIC/OpenTargets + kg_sentences.json + controls_sample.json)"]
        MODAL_BATCH["Modal Serverless GPU Batch (google/cellgemma-e4b + Stage 2 + all-vs-all)"]
        HF_DS[("Hugging Face Datasets (metadata.parquet, stage1_ranks.npz, stage2_lfc.npy, null_distributions.npz)")]
        CAT --> MODAL_BATCH --> HF_DS
    end

    subgraph LOCAL_CACHE ["Persistencia Local (~/.cache/phenocel/)"]
        IDX_CACHE[("Indices Locales Versionados (tahoe_solid, k562_aligned)")]
        INF_DB[("SQLite Inference Cache (SHA-256)")]
        ENR_DB[("SQLite Enrichment Cache (TTL 30d)")]
    end

    HF_DS -- "Descarga lazy verificada" --> IDX_CACHE

    subgraph CORE ["Nucleo PhenoCel (src/phenocel/ — Zero-GPU por defecto)"]
        INDEX["phenocel.index (Carga Parquet + CSR + float16)"]
        SCORING["phenocel.scoring (Espacio Dual NumPy <10 ms + Tau + Viabilidad)"]
        PROMPT["phenocel.inference.PromptBuilder (Plantilla estricta Gemma 4)"]
        DECODER["phenocel.inference.NumPyExpressionDecoder (Stage 2 en NumPy puro, 12.1 KB)"]
        ENRICH["phenocel.enrichment (Enrichr/g:Profiler + Europe PMC + Broad Hub local)"]
        REPORTS["phenocel.reports (Exportador HTML autocontenido + STRING-db)"]
    end

    subgraph BACKENDS ["Adaptadores Stage 1 (InferenceBackend)"]
        NULL_B["NullBackend (Zero-GPU estricto)"]
        HTTP_B["RemoteHTTPBackend (httpx -> Modal Serverless Endpoint)"]
        LOCAL_B["LocalTransformersBackend (Extra inference-local: GPU propia)"]
    end

    subgraph LIVE_GPU ["Computo Generativo On-Demand"]
        MODAL_LIVE["Modal Serverless HTTP Endpoint (google/cellgemma-e4b)"]
        LOCAL_GPU["GPU Local (bf16 o cuantizacion validada)"]
    end

    subgraph SURFACES ["Superficies y Composicion Agente"]
        CLI["CLI (phenocel)"]
        MCP["Servidor phenocel-mcp (FastMCP: stdio / streamable-http)"]
        AGENT["Cliente Agente (Claude Desktop, Cursor, Biomni)"]
        BIOMCP["Ecosistema Externo (BioMCP / ToolUniverse)"]
    end

    IDX_CACHE --> INDEX --> SCORING
    CLI --> INDEX
    CLI --> PROMPT
    CLI --> REPORTS
    MCP --> INDEX
    MCP --> PROMPT
    MCP --> ENRICH
    MCP --> REPORTS

    PROMPT --> INF_DB
    INF_DB -- "Cache miss" --> NULL_B
    INF_DB -- "Cache miss" --> HTTP_B
    INF_DB -- "Cache miss" --> LOCAL_B
    HTTP_B --> MODAL_LIVE --> DECODER
    LOCAL_B --> LOCAL_GPU --> DECODER
    INF_DB -- "Cache hit" --> DECODER
    DECODER --> SCORING

    SCORING --> ENRICH
    ENRICH <--> ENR_DB
    ENRICH --> REPORTS

    AGENT <--> MCP
    AGENT <--> BIOMCP
```

---

## 3. Diseño Detallado de las Capas (`src/phenocel/`)

### 3.1 `phenocel.schemas` — Contratos de Datos (Pydantic v2)

Capa de contratos inmutables y serializables a JSON Schema (consumidos directamente por FastMCP para validar argumentos y respuestas). Todos los modelos usan Pydantic v2 con `ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)`, rechazando campos extra, cadenas en blanco y valores `NaN`/`Inf`.

| Esquema | Responsabilidad | Campos clave e invariantes |
| :--- | :--- | :--- |
| **`PerturbationSpec`** | Especificación canónica de una perturbación individual o combinatoria | `modality` (`small_molecule` \| `crispr_knockdown` \| `cytokine` \| `clinical` \| `combinatorial`), `context_id` (`tahoe_solid` \| `k562_aligned`), `decoder_name` (uno de los 13 decodificadores oficiales), `drug_name`, `smiles` (canónico RDKit cuando aplica), `concentration_um` (`> 0`, registrado explícitamente con unidad $\mu\text{M}$), `gene_symbol` (normalizado HGNC en mayúsculas), `treatment_name` (requerido para `clinical`), `components` (para `combinatorial`: mínimo 2 componentes estrictamente atómicos —sin anidamiento— con `context_id` y `decoder_name` idénticos al padre). |
| **`PerturbationPrediction`** | Resultado completo de una predicción Stage 1 + Stage 2 | `spec: PerturbationSpec`, `stage1_up: list[str]`, `stage1_down: list[str]` (orden estricto preserva magnitud residual), `genes: list[str]`, `predicted_lfc: list[float]`, `predicted_expr: list[float]` (longitudes idénticas a `genes` y `predicted_expr >= 0.0`), `n_repeats: int` ($\ge 1$), `provenance: ProvenanceBlock`, `toxicity: ToxicityAlert`. |
| **`MatchResult`** | Candidato devuelto por búsqueda inversa (Modos A, B o C) | `perturbation_id`, `name`, `modality`, `context_id`, `concentration_um` (`> 0`), puntuaciones de espacio primario (`stage1_xsum`, `stage1_xcos`) y secundario (`stage2_xsum`, `stage2_xcos`, `stage2_spearman` $\in [-1, 1]$), `tau_score` ($\in [-100, +100]$), `promiscuity_score` ($\in [0, 1]$), `viability_stress_score`, `target_specificity_score`, `toxicity_alert: ToxicityAlert`, metadatos curados (`moa`, `clinical_phase`, `known_targets`), `matched_genes_up`, `matched_genes_down`, `provenance: ProvenanceBlock`. |
| **`ProvenanceBlock`** | Auditoría, guardrails de precisión/dominio y reproducibilidad completa de cada resultado | `model_id` (`google/cellgemma-e4b`), `model_revision`, `context_id` (`tahoe_solid` \| `k562_aligned`), `cell_lineage` (autocompletado desde `CONTEXT_LINEAGE_MAP` si se omite), `decoder_name`, `backend_type` (`null` \| `remote_http` \| `local_transformers`), `quantization` (`bf16` \| `int8` \| `nf4` \| `n/a`), `precision_warning` (autocompletado obligatorio cuando `quantization` es `int8`/`nf4`, rechaza blanco), `domain_status` (`in_distribution` \| `zero_shot_OOD`, obligatorio sin valor por defecto), `prompt_sha256` (hex SHA-256 de 64 caracteres), `index_version`, `concentration_um` (`> 0`), `n_repeats` ($\ge 1$), `cache_hit: bool`, `timestamp_utc`, `research_use_only_notice` (aviso RUO por defecto, rechaza blanco). |
| **`ToxicityAlert`** | Señal estructurada de posible confusión por citotoxicidad/estrés | `viability_stress_score: float`, `severity` (`none` \| `moderate` \| `high`), `is_pan_toxic_confounder: bool`, `stress_genes_triggered: list[str]`, `advisory_note: str` (no vacío). |
| **`TargetDetailModel`** | Evidencia por diana en Modo C | `gene` (HGNC mayúsculas), `desired_sign` (`1` \| `-1`), `stage2_lfc`, `stage1_weight`. |
| **`TargetBasalSummary`** | Diagnóstico basal y rango LFC en catálogo por diana (Modo C, Zero-GPU) | `gene`, `desired_direction` (`up` \| `down`), `basal_mean_expr`, `basal_expressed_frac`, `basal_expr_source` (`injected` \| `controls_sample` \| `unavailable_in_v0.1_index`), `n_catalog_rows_checked`, `n_negative_lfc_rows`, `n_positive_lfc_rows`, `lfc_min`, `lfc_median`, `lfc_max`, `warning` (alerta explícita ante `n_negative_lfc_rows == 0` / soft-clamp basal `0.0` o `basal_mean_expr < 0.10`). |
| **`CandidateDiagnostic`** | Diagnósticos por candidato e identificadores químicos canónicos | `perturbation_id`, `promiscuity_alert`, `smiles_canonical`, `inchikey` (cargados lazy desde `metadata.parquet` en `PhenoCelService`), `aggravated_genes_up`, `aggravated_genes_down`, `target_details: list[TargetDetailModel]`. |
| **`SearchDiagnosticsModel`** | Espejo serializable 1:1 de `phenocel.scoring.types.SearchDiagnostics` | `context_id`, `index_version`, `mode`, `query_origin`, `direction`, `rank_metric`, `top_n`, `tau_calibration_method`, `strict_sign`, filtros aplicados, conteos totales/elegibles/devueltos, cobertura génica, `missing_genes`, `conflicting_genes`, `undersized_signature`, `undersized_warning`, `background_policy`, `background_n`, `mixed_modality_background_diagnostic`, `decoder_background_n`, `targets_missing`. |
| **`ScreeningResponse`** | Sobre canónico para Modos A, B y C (CLI JSON y MCP) | `mode` (`mode_a_phenocopy` \| `mode_b_reversal` \| `mode_c_target_modulation`), `query_summary`, `results: list[MatchResult]`, `candidate_diagnostics: list[CandidateDiagnostic]` (misma longitud que `results`), `diagnostics: SearchDiagnosticsModel`, `target_basal_summaries: list[TargetBasalSummary]`, `warnings`, `provenance: ProvenanceBlock` (garantizado incluso si `results == []`), `research_use_only_notice`. |
| **`SimulationResponse`** | Sobre canónico para simulación directa (*forward*) + búsqueda opcional | `prediction: PerturbationPrediction`, `search_results: ScreeningResponse \| None`, `cache_hits`, `cache_misses`, `warnings`, `research_use_only_notice`. |
| **`ExplainMatchResponse`** | Sobre de explicación biológica profunda de un par consulta–candidato | `context_id`, `query_label`, `candidate: MatchResult`, `candidate_diagnostic: CandidateDiagnostic`, `leading_edge_up`, `leading_edge_down`, `aggravated_genes_up`, `aggravated_genes_down`, `broad_hub_metadata` (incluyendo `smiles_canonical` e `inchikey`), `enrichment`, `literature`, `toxicity_alert`, `provenance`, `third_party_privacy_notice`, `research_use_only_notice`. |
| **`ExportReportResponse`** | Sobre devuelto tras exportar un reporte HTML autocontenido | `output_path`, `title`, `n_results`, `context_id`, `provenance_summary`, `warnings`, `research_use_only_notice`. |

---

### 3.2 `phenocel.inference` — Prompting Determinista, Stage 2 NumPy y Backends

Esta capa encapsula todo el contrato con `google/cellgemma-e4b` sin filtrar detalles de tokenización o pesos al resto del sistema.

#### 3.2.1 `PromptBuilder` (Determinista y No-Conversacional)

`google/cellgemma-e4b` es un modelo **estrictamente no-conversacional** entrenado sobre una plantilla fija. Cualquier desviación (mensajes `system`, token `<|think|>`, o doble `<bos>`) degrada las predicciones. `PromptBuilder` impone las siguientes reglas verificadas:

1. **Envoltorio de turno exacto:**
   `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`
   Tokenizado siempre con `add_special_tokens=False` y criterios de parada `eos_token_id=[tokenizer.eos_token_id, eot_id]` donde `eot_id = tokenizer.convert_tokens_to_ids("<turn|>")`.
2. **Preámbulo verbatim obligatorio:**
   `"Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression."`
3. **Estructura fija del cuerpo:**
   `{PREAMBLE}\n\n{perturbation_text}\n\nSource: {top_1000_ctrl_genes}\n\nMean Global prediction: {top_1000_baseline_genes}\nTarget: `
   donde `Source:` lista los top-1,000 genes con expresión `> 0` ordenados de mayor a menor y `Mean Global prediction:` hace lo propio sobre `np.maximum(0.0, ctrl_expr + mean_delta_global)` usando el archivo `decoders/<dataset>/mean_delta_global.json` correspondiente.
4. **Serialización de `perturbation_text` por modalidad:**
   - **Molécula pequeña:** `Drug name: {name}\nDrug SMILES: {canonical_smiles}\nConcentration: {conc} uM`.
   - **CRISPR knockdown:** `Gene knockdown: {kg_sentences[GENE]}` extraído del recurso oficial `kg_sentences.json` (30.8 MB); **nunca** el símbolo génico desnudo.
   - **Citoquina:** símbolo génico seguido de su entrada en `kg_sentences.json`.
   - **Combinatoria:** concatenación secuencial de cada bloque individual respetando su formato exacto.

#### 3.2.2 `NumPyExpressionDecoder` (Stage 2 en NumPy Puro)

Reconstruye los vectores continuos `(predicted_expr, predicted_lfc)` a partir de los tokens parseados (`+GENE`, `-GENE`) descartando símbolos fuera del vocabulario del dataset y preservando estrictamente el rango `rank` (0-indexado dentro de `up` y de `down`).

- **Artefactos cargados por decodificador (`decoders/<dataset>/`):** `config.json` (`input_dim=12`, `hidden_dims=[32, 32, 32]`), `mean_delta_global.json`, y `model.safetensors` (**12,100 bytes** exactos verificados en `tahoe` y `k562`) vía `safetensors.numpy.load_file`.
- **Disposición verificada de tensores en `model.safetensors`:** en la implementación oficial de PyTorch, `self.bn0` se registra como atributo propio y simultáneamente como primera capa de `self.mlp` (`nn.Sequential`), por lo que sus parámetros aparecen duplicados de forma idéntica bajo `bn0.*` y `mlp.0.*` (`weight`, `bias`, `running_mean`, `running_var`, `num_batches_tracked`). `NumPyExpressionDecoder.from_safetensors()` verifica `np.array_equal` entre `bn0.*` y `mlp.0.*` (fallando explícitamente si divergen) y aplica `BatchNorm1d` **estrictamente una vez** ($\epsilon = 10^{-5}$), seguido de las cuatro capas lineales `mlp.1`, `mlp.3`, `mlp.5` (con `ReLU`) y `mlp.7` (salida `32 -> 1`).
- **Vector de características por gen predicho (13 dimensiones):**
  `[is_up, float(rank), float(len(up)), float(len(down)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, baseline[idx]]`
  (los 8 valores `[0.0]*7 + [1.0]` corresponden al *one-hot* de la tarea residual `mean_global`).
- **Cómputo en ~25 líneas de NumPy (`float32`):**
  1. `BatchNorm1d` en modo evaluación usando `bn0.running_mean`, `bn0.running_var`, `bn0.weight`, `bn0.bias` ($\epsilon = 10^{-5}$).
  2. Tres capas densas con activación `ReLU` (`np.maximum(0.0, x @ W.T + b)`) en `mlp.{1,3,5}` y proyección lineal de salida `mlp.7` `(32 -> 1)`.
  3. *Soft-clamp* exponencial tipo ELU escalado por la expresión `baseline[idx]` (`eps = 1e-6`, `max_exp_arg = 88.0`), garantizando `baseline + residual_delta >= 0`.
  4. Reconstrucción final: `predicted_expr = baseline + residual_vec` y `predicted_lfc = predicted_expr - ctrl_expr`.
- **Paridad numérica:** verificada en tests unitarios contra la implementación de referencia en PyTorch con tolerancia `< 1e-5`.

#### 3.2.3 Protocolo `InferenceBackend`, Adaptadores y `ForwardSimulator`

Todos los motores Stage 1 implementan una interfaz mínima asíncrona (`generate_stage1(prompt: str, params: SamplingParams) -> list[str]`, más soporte opcional por lote `generate_stage1_batch`), ensamblados por `create_backend_from_env()` (`src/phenocel/inference/backends/`):

1. **`NullBackend` (por defecto en modo Zero-GPU):** no ejecuta generación. Permite operar el 100% de las búsquedas sobre índices precomputados; si el usuario invoca `simulate_perturbation`, lanza `BackendUnavailableError` con instrucciones accionables para configurar `PHENOCEL_REMOTE_URL` o instalar `phenocel[inference-local]`.
2. **`RemoteHTTPBackend` (`remote_http.py`):** cliente `httpx.AsyncClient` con reintentos exponenciales (429/502/503/504, respetando `Retry-After`), autenticación *Bearer* redactada en errores y *timeouts* conscientes de *cold-start* (`connect=30 s`, `read=300 s`) contra `GET /health` y `POST /v1/generate_stage1`. Transmite únicamente los prompts ya construidos por `PromptBuilder` (y parámetros de muestreo Gate 3) y recibe cadenas crudas `+GENE`/`-GENE`; Stage 2 se ejecuta siempre localmente con `NumPyExpressionDecoder`.
3. **`LocalTransformersBackend` (`local_hf.py`):** ejecuta `importlib.import_module(...)` diferido de `torch`, `transformers` (y opcionalmente `bitsandbytes`) exclusivamente dentro de `_load_model()`. Carga `google/cellgemma-e4b` en `device_map={"": 0}` (`bfloat16` de referencia o cuantización validada en Gate 5: `nf4` por defecto en GPU local de 12–16 GB para moléculas pequeñas / `int8` para máxima fidelidad local en CRISPRi), aplicando obligatoriamente `llm_int8_skip_modules=list(BNB_SKIP_MODULES)` con **`"lm_head"` explícito** junto a `"embed_tokens"`, `"embed_tokens_per_layer"`, `"per_layer_model_projection"`, `"per_layer_input_gate"` y `"per_layer_projection"` en `torch.bfloat16` (evitando la regresión de `transformers==5.25.0` donde sobrescribir `llm_int8_skip_modules` desactiva la protección implícita de `lm_head`), auditado post-carga por `audit_quantized_model()` y con `precision_warning` diferenciado por modalidad.
4. **`ForwardSimulator` (`simulator.py`):** orquesta Stage 1 (vía `InferenceCache` + `InferenceBackend`), desduplicación `first_occurrence_wins_across_signs`, reconstrucción Stage 2 nativa con `NumPyExpressionDecoder` (con clamp defensivo `>= 0.0` antes de proyectar a `output_genes`), agregación multi-réplica `w_bar` y cálculo del guardrail Szalai (`compute_szalai_toxicity`) exactamente sobre el coseno de `stage1_weights` (`w_bar`) frente a la plantilla de 10 genes con prefijos `+`/`-` en `stress_genes_triggered`.
   - **Contrato `ProvenanceBlock.prompt_sha256` multi-réplica:** se fija determinísticamente como `prompt_sha256_0` cuando `n_repeats == 1`, y como `SHA-256("\n".join(prompt_sha256_by_repeat))` cuando `n_repeats > 1` (`aggregate_repeat_prompt_sha256`).

#### 3.2.4 Caché SQLite Determinista (SHA-256, Segura en Windows)

Ubicada en `$PHENOCEL_CACHE_DIR/inference_cache.sqlite` (por defecto `~/.cache/phenocel/inference_cache.sqlite`), inicializada de forma estrictamente *lazy* en el primer `set()` (cero archivos creados al importar o leer en vacío) y operando con `contextlib.closing(sqlite3.connect(...))` + **`PRAGMA journal_mode=DELETE`** para liberar *handles* de forma determinista en Windows sin ficheros auxiliares `-wal`/`-shm`. Cada invocación de Stage 1 se indexa por una clave SHA-256 libre de ambigüedad sobre JSON UTF-8 canónico (`InferenceCache.make_key`):

```text
cache_key = SHA-256(json([
    model_id, model_revision, quantization, prompt_utf8,
    temperature_norm, max_new_tokens, repeat_index
    [, {"seed": ..., "top_k": ..., "top_p": ...}]   # solo si difieren de Gate 3 defaults
]))
```

Almacena los tokens Stage 1 crudos, motivo de parada, conteo de tokens, latencia, `backend_type`, `precision_warning` y marca temporal UTC. Evita re-incurrir en costes de GPU o latencia de red ante consultas repetidas en sesiones CLI o agentes MCP.

---

### 3.3 `phenocel.index` — Índices Locales, Contextos Alineados y Pipeline Offline

#### 3.3.1 Descarga Lazy y Gestión Local

Los índices se publican en Hugging Face Datasets con versionado semántico (`v0.1`, etc.). `IndexRegistry` (`src/phenocel/index/registry.py`) resuelve la raíz local con precedencia determinista: argumento explícito `root` > variable de entorno `$PHENOCEL_INDEX_ROOT` > `$PHENOCEL_CACHE_DIR/indices` > `~/.cache/phenocel/indices`, bajo el layout `<root>/<version>/<context_id>/` (donde los 5 artefactos obligatorios son `manifest.json`, `metadata.parquet`, `stage1_ranks.npz`, `stage2_lfc.npy` y `null_distributions.npz`).

- **Repositorio público por defecto (`DEFAULT_INDEX_REPO_ID`) y ejecución offline estricta:** `registry.py` define `DEFAULT_INDEX_REPO_ID = "blaasshhh/phenocel-indices"` (re-exportado en `phenocel.index`) y resuelve el origen remoto con precedencia determinista: argumento explícito `repo_id` > variable de entorno `$PHENOCEL_INDEX_REPO_ID` > `DEFAULT_INDEX_REPO_ID`. Asignar `PHENOCEL_INDEX_REPO_ID` a cadena vacía (`""`), `"none"`, `"disabled"` u `"off"` desactiva explícitamente las descargas remotas (`repo_id = None`) sin activar `offline=True`. Si los 5 archivos ya existen localmente, `ensure_local()` no realiza tráfico de red y valida tamaños contra `manifest.json` (`file_sizes_bytes`). El modo offline (`offline=True`, `$PHENOCEL_OFFLINE` o `$HF_HUB_OFFLINE`) impide cualquier llamada remota; `huggingface_hub` se importa de forma *lazy* únicamente dentro de la rama de descarga.
- **Ancla criptográfica de confianza en descarga remota (`PINNED_MANIFEST_SHA256`):** `manifest.json` no puede firmarse a sí mismo dentro de `sha256_map`. Para `v0.1`, `registry.py` fija los digests SHA-256 verificados de `manifest.json` (`tahoe_solid`: `187427285eb4da09f7e2d0d49b5f419a9ed72fa64da69e6637cbc53ab0e945b5`; `k562_aligned`: `004f87204adfc7a3b01aa6f65fc3f6bed40a76a54c3841759079ca424c1091ec`). Al descargar artefactos faltantes, `ensure_local()` baja primero `manifest.json`, exige coincidencia exacta con el ancla fijada (o `expected_manifest_sha256`), y rechaza versiones sin ancla con `IndexIntegrityError` salvo `allow_unpinned_manifest=True` explícito. Cada artefacto descargado se verifica por SHA-256 contra `sha256_map` y se elimina inmediatamente del disco si falla. En carga local directa (`ContextIndex.from_dir(...)` o `verify(..., verify_pinned_manifest=False)`), se validan tamaños y `sha256_map` contra el `manifest.json` del directorio sin bloquear fixtures sintéticos.

#### 3.3.2 Los Dos Contextos Celulares Alineados (v0.1)

La inspección directa de `controls_sample.json` (65.2 MB) verificó que el archivo oficial solo contiene 2 datasets (`tahoe` con 19,720 genes y `k562` con 18,238 genes, con **18,127 genes compartidos** = 99.4% de K562) cuyas escalas de normalización difieren en **~8x en suma de UMIs** (`sum(expm1(expr)) = 1543.0` en `tahoe` frente a `12142.0` en `k562`) y con identidad de linaje incompatible (p.ej. `EGFR=0.895` en `tahoe` vs `EGFR=0.000` en `k562`).

Para impedir comparaciones cruzadas biológicamente inválidas, `phenocel.index` separa los índices v0.1 en **dos contextos estrictamente alineados**:

| Contexto (`context_id`) | Células control base | Vocabulario ($G$) | Modalidades y decodificadores | Propósito arquitectónico |
| :--- | :--- | :---: | :--- | :--- |
| **`tahoe_solid`** | 100 células nativas `tahoe` (suma UMI `1543.0`, tumor sólido: `EGFR`, `VIM`, `KRT7`) | 19,720 | Moléculas pequeñas → decodificador `tahoe` | Reversión de firma patológica (Modo B), modulación en tumor sólido (Modo C), MoA Self-Retrieval |
| **`k562_aligned`** | 100 células control `k562` (suma UMI `12142.0`, eritroleucemia: `HBG2`, `MYC`, `HDAC1`, `BCR`, `ABL1`) | 18,127 *(intersección exacta)* | CRISPRi → `k562` nativo; Moléculas pequeñas → **mismas células `k562` renormalizadas `12142.0 -> 1543.0` UMIs (`log1p`)** + decodificador `tahoe` | Búsqueda cross-modalidad CRISPR ↔ Fármaco sobre el mismo linaje celular (aprovechando Pearson $\Delta$ `0.73±0.01` de `tahoe` en *Unseen Cell Line*) |

*(La justificación bioinformática detallada y los controles positivos del piloto están especificados en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)).*

#### 3.3.3 Formato Exacto de Artefactos en Disco y Presupuesto de Memoria (`v0.1` Verificado)

Cada directorio de contexto (`tahoe_solid`: $M = 2{,}763,\; G = 19{,}720$; `k562_aligned`: $M = 3{,}191,\; G = 18{,}127$) contiene cinco artefactos inmutables alineados por el índice de fila contiguo `row_index` ($0 \dots M-1$) y el vector de vocabulario `gene_vocab` ($0 \dots G-1$):

| Archivo | Formato, contrato y estructura exacta (`v0.1`) | Tamaño real en disco (`tahoe_solid` / `k562_aligned`) | Rol en tiempo de consulta |
| :--- | :--- | :---: | :--- |
| `manifest.json` | JSON UTF-8 (**29 claves**: `index_version`, `context_id`, `cell_lineage`, `model_id`, `model_revision`, `serving_engine`, `quantization`, `sampling_params`, `max_model_len`, `max_new_tokens`, `concentration_um`, `n_repeats`, `control_cell_strategy`, `control_cell_indices`, `umi_scale`, `decoders_used`, `gene_vocab`, `n_perturbations`, `n_drugs`, `n_crispr`, `n_genes`, `stage1_dtype`, `stage2_dtype`, `stage2_zscore_contract`, `szalai_panel`, `null_config`, `file_sizes_bytes`, `sha256_map`, `created_at_utc`) | `0.26 MiB` / `0.24 MiB` | Validación SHA-256, mapeo `gene -> col_idx` y contratos de reproducibilidad |
| `metadata.parquet` | Apache Parquet (ZSTD), **25 columnas exactas**: `row_index`, `perturbation_id`, `name`, `benchmark_alias`, `modality`, `smiles_canonical`, `inchikey`, `concentration_um`, `gene_target`, `moa`, `moa_list`, `clinical_phase`, `inclusion_tier`, `known_targets`, `merged_synonyms`, `decoder_used`, `n_valid_repeats`, `stage1_nnz`, `stage1_mean_directional_stability`, `promiscuity_score`, `viability_stress_score`, `viability_stress_raw_cosine`, `stress_genes_triggered`, `l2_offtarget_norm`, `stage2_l2_norm` | `0.27 MiB` / `0.31 MiB` | Filtrado rápido, guardrails precomputados y metadatos Broad Hub sin red |
| `stage1_ranks.npz` | `scipy.sparse.csr_matrix` `(M, G)` en `float32` con pesos firmados de rango recíproco ($w_r = \pm 1 / \log_2(r + 1)$) agregados sobre `n_repeats=5` tras desduplicación **`first_occurrence_wins_across_signs`** (el primer token válido por gen fija el signo y descarta repeticiones/conflictos de cola antes de Stage 1 y Stage 2) | `12.61 MiB` (`2.71M` nnz) / `49.23 MiB` (`11.23M` nnz) | Scoring primario invariante al ensayo (`XSum`, `XCos`) |
| `stage2_lfc.npy` | `np.ndarray` denso `(M, G)` en `float16` con el LFC medio de `NumPyExpressionDecoder` (reconstruido sobre vocabulario nativo con clamp defensivo `>= 0.0` antes de proyectar `k562_aligned` a `shared_18127`); **carga estándar vía `np.load(..., mmap_mode="r")`** | `103.92 MiB` / `110.33 MiB` | Scoring secundario continuo (`XSum`, `XCos`, Spearman $\rho$) y firmas RNA-seq externas sin consumir RAM fija |
| `null_distributions.npz` | Comprimido con **27 arrays** (25 `float32` + `background_n`/`row_count` en `int32`) cubriendo las **8 claves métricas** (`stage1_xsum_n100`, `stage1_xsum_n150`, `stage1_xcos_n100`, `stage1_xcos_n150`, `stage2_xsum_n100`, `stage2_xsum_n150`, `stage2_xcos_n100`, `stage2_xcos_n150` → `q_<m>` de forma **`(M, Q)`** [`(2763, 301)` / `(3191, 301)`], `theta95_<m>` y `promiscuity_<m>` más `quantile_grid`, `background_n`, `row_count`) sobre la **rejilla refinada en cola `Q=301`** (`90` nodos `[0.00, 0.90)` paso `0.01` + `50` nodos `[0.90, 0.95)` paso `0.001` + `161` nodos `[0.95, 1.00]` paso `0.0003125`, `method="hazen"`) | `21.85 MiB` / `25.47 MiB` | Calibración $\tau$ empírica $O(\log Q)$ (`|Δtau| < 0.05` en cola $\ge 95\%$) |

**Contratos estadísticos embebidos en `manifest.json` (`v0.1`):**
- **`STAGE2_ZSCORE_CONTRACT`:** todo cálculo de robust Z-score sobre Stage 2 parte de `stage2_lfc.npy` ya persistido en `float16` promovido a `float64` (`source_dtype="float16_persisted_promoted_to_float64"`), con `eps=1e-8` y jerarquía determinista de escala `["1.4826*mad", "1.4826*nz_mad", "nz_iqr/1.349", "nz_std", "mean_abs_dev", "constant_zero"]` (reutilizada idénticamente por `phenocel.scoring` en Fase 3).
- **Estandarización Szalai anclada en fármacos:** `viability_stress_score` se estandariza exclusivamente sobre la subpoblación `modality == "small_molecule"` (`szalai_ref_modality="small_molecule"`, registrando `szalai_ref_median`, `szalai_ref_mad` y `szalai_ref_scale` en `manifest.json`) para evitar sesgo de composición al mezclar fármacos y CRISPRi en `k562_aligned`.

**Presupuesto real medido en RAM y latencia (`v0.1`, `mmap_mode="r"` en `stage2_lfc.npy`):**
- **Carga en `ContextIndex` (`src/phenocel/index/store.py`):** `stage1_ranks.npz` (CSR en disco) se convierte **una sola vez** a `scipy.sparse.csc_matrix` ordenado al cargar y se libera inmediatamente el CSR, optimizando el *slicing* de columnas `stage1_csc[:, S_q]` en tiempo de consulta; `stage1_row(row)` aplica memoización ligera por fila (`dict[int, tuple[cols, vals]]`, solo lectura) para amortizar consultas indexadas repetidas; `null_distributions.npz` carga cada matriz `q_<m>` (~3.7 MiB) bajo demanda abriendo el `.npz` dentro de un *context manager* sin retener *file handles*; `ContextIndex.close()` / `__enter__`/`__exit__` cierra de forma idempotente el `_mmap` subyacente en Windows.
- **`tahoe_solid` (`2,763 × 19,720`):** carga fría **`0.221 s`** (`< 2.0 s`, S2B verify `0.280 s`), buffers en RAM tras carga **`21.97 MiB`** (`stage1_csc = 20.77 MiB`, `34.72 MiB` tras cargar claves nulas), RAM privada estable delta **`59.03 MiB`** (`<= 150 MiB`), pico transitorio CSR→CSC delta **`78.62 MiB`**, `WorkingSet` tras carga `151.02 MiB` (`264.36 MiB` tras `warmup_stage2` al paginar el archivo `mmap` de `103.92 MiB`).
- **`k562_aligned` (`3,191 × 18,127`):** carga fría **`0.738 s`** (`< 2.0 s`, S2B verify `0.526 s`), buffers en RAM tras carga **`87.13 MiB`** (`stage1_csc = 85.77 MiB`, `101.88 MiB` tras cargar claves nulas), RAM privada estable delta **`125.89 MiB`** (`<= 150 MiB`), pico transitorio CSR→CSC delta **`210.59 MiB`** (al coexistir brevemente CSR y CSC durante la conversión), `WorkingSet` tras carga `217.50 MiB` (`338.13 MiB` tras `warmup_stage2` al paginar el archivo `mmap` de `110.33 MiB`).

#### 3.3.4 Pipeline Offline de Indexación (`scripts/`)

El pipeline batch se ejecuta en Modal y desacopla cuatro fases idempotentes:
1. **Curación y alineación:** canonicalización SMILES con RDKit (Broad Drug Repurposing Hub), filtrado de genes diana contra `kg_sentences.json` (COSMIC/OpenTargets), y preparación de células control (`tahoe_solid` y `k562_aligned`).
2. **Inferencia Stage 1 distribuida:** particionado en lotes sobre workers GPU en Modal con persistencia incremental en un **Modal Volume** indexado por `prompt_sha256` (tolerante a reinicios o *preemption*).
3. **Reconstrucción Stage 2 y estadísticas globales:** ejecución en CPU con `NumPyExpressionDecoder`, agregación sobre `n_repeats`, cálculo de `viability_stress_score` y norma $L_2$ off-target, y construcción de la matriz biológica real *all-vs-all* para `null_distributions.npz`.
4. **Empaquetado y publicación:** generación de `manifest.json` con hashes SHA-256, validación de integridad de esquemas y subida versionada a Hugging Face Datasets.

---

### 3.4 `phenocel.scoring` — Motor Vectorizado en Espacio Dual

`DualSpaceScorer` (`src/phenocel/scoring/`) opera íntegramente sobre vistas NumPy/SciPy en memoria desacoplado de `phenocel.index` mediante los `Protocol`s estructurales `ScoringIndex` y `CandidateTable` (`types.py`), preservando el DAG estricto y paridad matemática 1:1 con `scripts/build_null_distributions.py`:

1. **Constructores de consulta y proyección cruzada Stage 1 ↔ Stage 2:**
   - `signature_query(up_genes, down_genes)` (`origin="external_signature"`): normaliza símbolos HGNC (`.strip().upper()`), conserva la primera aparición, excluye y reporta conflictos entre ambas listas (`conflicting_genes`) y genes fuera de vocabulario (`missing_genes`), y asigna pesos de rango recíproco $w_r = \pm 1 / \log_2(r + 1)$ sobre la lista filtrada al vocabulario. Al evaluar Stage 2, reutiliza estos pesos sobre $S_q = U_q \cup D_q$ frente al $z$ robusto de cada candidato.
   - `lfc_query(lfc)` (`origin="external_lfc"`): normaliza claves, rechaza valores no finitos (`NaN`/`Inf`/`bool`) y **claves duplicadas tras normalización** con `ValueError`. En **Stage 1**, ordena `lfc > 0` por `(-lfc, col_idx)` y `lfc < 0` por `(lfc, col_idx)` asignando $\pm 1 / \log_2(r + 1)$ (invariante a escala y *outliers* de RNA-seq externo). En **Stage 2**, rellena con `0.0` los genes ausentes del vocabulario del contexto y aplica `robust_zscore` (`STAGE2_ZSCORE_CONTRACT`, `eps = 1e-8` y jerarquía determinista de fallback).
   - `indexed_query(row)` (`origin="catalog_indexed"`): extrae la fila Stage 1 memoizada y el $z$ robusto de `stage2_lfc[row]` (`float16 -> float64`), fijando `exclude_row = row` para excluir el autopar.
2. **Scoring en Espacio Primario (Stage 1) y Secundario (Stage 2):**
   - Selección determinista Top-$N$ por polaridad (`select_top_extreme`) restringida a $N \in \{100, 150\}$ (valores con matriz nula precomputada; cualquier otro $N$ lanza `ValueError`). **Defaults calibrados empíricamente en S3B (`benchmarks/results_v0.1.json`):** `top_n = 150` y `rank_metric = "stage1_xsum"` (alineado con `primary_promiscuity_key = "stage1_xsum_n150"`, superior a `n=100` y `stage1_xcos` en recuperación top-10/MRR de Benchmark 1 no-tóxico [`mR10`/`qR10`/`mMRR`, con `mAUC` global ~0.002–0.003 inferior] y en las métricas clave de Benchmark 2 K562). Si $|U_q| < N$ o $|D_q| < N$, `SearchDiagnostics` marca `undersized_signature = True` con advertencia diferenciada por métrica (`undersized_warning`): en `*_xsum` advierte que las magnitudes $|\tau|$ se atenúan de forma conservadora hacia `0`, mientras que en `*_xcos` advierte que $|\tau|$ puede inflarse en firmas cortas por mayor varianza del coseno en subconjuntos pequeños.
   - En Stage 1 ejecuta `stage1_csc[:, S_q]` con `COSINE_EPS = 1e-12` (paridad exacta con S2B). En Stage 2 calcula `Stage2RowStats` (mediana/escala por fila sobre `stage2_lfc` `float16 -> float64`, lazy o vía `warmup_stage2()`). Las métricas del espacio secundario y `stage2_spearman` se computan únicamente sobre los `top_k` ganadores. **Guardia anti-`NaN` en `stage2_spearman`:** devuelve `None` si $|S_q| < 2$ y `0.0` (recortado a `[-1, 1]`, nunca `NaN`) si la varianza de rangos de consulta o candidato sobre $S_q$ es `0.0`.
3. **Calibración $\tau$ Empírica, Filtros Post-Calibración y Contrato Direccional de Genes:**
   - **Modos A y B (`tau_calibration_method = "null_quantiles_all_vs_all"`):** `compute_tau_vectorized()` compara en `float32` sobre `q_<metric>` `(M, 301)` con *fallback* exacto `np.searchsorted(q_row_f64, abs_s_f64, side="left")` en toda fila donde `q_rows_f32` toca `float32(|s|)` o hay *overflow*, e interpolación lineal estrictamente en `float64` (paridad `< 1e-12` con `compute_tau_from_quantiles`). `promiscuity_score` se toma siempre de la misma clave `<rank_metric>_n<top_n>`.
   - **Filtros post-calibración (antes de `top_k`, sin recalibrar el nulo):** `modalities`, `clinical_phases` (comparación case-insensitive tras `.strip()`, excluyendo `None`), `max_promiscuity`, `exclude_high_toxicity` (filtra `severity == "high"`, es decir `viability_stress_score > 3.0`) y `strict_sign = True` ($\tau > 0$ en `mimic`, $\tau < 0$ en `reverse`).
   - **Convenio unificado de `matched_genes_up` / `matched_genes_down`:** Definido por la **dirección terapéutica deseada en el candidato** $\delta_g \in \{+1, -1\}$ y el valor activo $r_{k,g}$ del espacio de ranking (`w_{k,g}` en Stage 1, `z_{k,g}` en Stage 2, `LFC_{k,g}` en Modo C): `matched_genes_up` = $\{g : \delta_g = +1 \land r_{k,g} > 0\}$ ordenados por `(-r_{k,g}, col_idx)` y `matched_genes_down` = $\{g : \delta_g = -1 \land r_{k,g} < 0\}$ ordenados por `(r_{k,g}, col_idx)`. Así `mimic(U, D)` produce idénticos `matched_genes_up/down` que `reverse(D, U)`. En Modo B (`reverse`), `ScoredCandidate` expone además `aggravated_genes_up` ($g \in U_q$ con $r_{k,g} > 0$) y `aggravated_genes_down` ($g \in D_q$ con $r_{k,g} < 0$).
4. **Modo C (`target_modulators`) y Guardrails Calibrados (S3B):**
   - `target_specificity_score` opera sobre **LFC Stage 2 crudo** (`float16 -> float64`) usando `stage2_l2_norm` en $O(M \cdot |T|)$ (invariante a escala por fila sin desplazar el cero natural de LFC), con `modalities = ("small_molecule",)` y `strict_sign = True` por defecto.
   - **Calibración $\tau$ en Modo C (`tau_calibration_method = "same_decoder_catalog_percentile"`):** percentil empírico con signo sobre el catálogo real restringido estrictamente a filas con el **mismo `decoder_used`** (sin cruzar decodificadores en crudo; `0.0` si $s_k = 0$ o $K_{\text{dec}} \le 1$). El ranking prioriza `tau_score` intra-decodificador y desempata por `target_specificity_score` (idéntico al orden por especificidad en consultas mono-decodificador y coherente si el llamador mezcla decodificadores con `modalities=None`). `SearchDiagnostics` reporta el tamaño real del fondo del decodificador activo (`background_n = K_{\text{dec}} - 1` cuando hay un único decodificador, p. ej. `2,762` para fármacos en `k562_aligned`) junto al mapa completo `decoder_background_n`, exponiendo `metadata.promiscuity_score` (`stage1_xsum_n150`) y `TargetDetail` por diana. *(La exposición de expresión basal de la diana desde `controls_sample.json` o vector compacto queda como handoff documentado para S4A; en S3B se verificó empíricamente que genes con basal `0.0` en las 5 células control indexadas —como `GPNMB` en `tahoe_solid` o `EGFR` en `k562_aligned`— no pueden generar LFC negativos bajo el soft-clamp no negativo de `ExpressionDecoder`).*
   - **Guardrails calibrados empíricamente en S3B (`benchmarks/results_v0.1.json`):** `STRESS_ALERT_Z = 2.0`, `STRESS_HIGH_Z = 3.0` (`<= 2.0` → `severity="none"`, `is_pan_toxic_confounder=False`; `(2.0, 3.0]` → `"moderate"`, `True`; `> 3.0` → `"high"`, `True`, con notas deterministas diferenciadas; validados por máximo F1 de contraste en `Z=2.0` [`OR=4.48`, `p=1.20e-8` en `tahoe_solid`] y tasa de falsos positivos benignos `<5%` en `Z=3.0` [`OR=9.98`, `p=8.25e-12`]) y `PROMISCUITY_ALERT_THRESHOLD = 0.15` (percentil ~87–88 en ambos contextos: `11.7%` `tahoe_solid`, `13.2%` `k562_aligned`). Todo `MatchResult` emitido por `results.py` lleva `ProvenanceBlock` con `backend_type="null"`, `domain_status="in_distribution"`, `cache_hit=False` y aviso RUO, mientras `SearchDiagnostics` expone `query_origin`, cobertura, `background_policy`, `background_n`, `decoder_background_n`, `mixed_modality_background_diagnostic` y `tau_calibration_method`.
   - **Latencias medidas en CPU (`benchmarks/s3a_scoring_latency.json`, `top_k=25`, todas `P50 / P95`):**
     - **Modo B (Stage 1 `stage1_xsum_n150`, núcleo `search_core`):** firma discreta `4.37 / 5.21 ms` (`tahoe_solid`) y `7.57 / 10.15 ms` (`k562_aligned`); mapa LFC `4.34 / 4.79 ms` (`tahoe_solid`) y `7.13 / 7.79 ms` (`k562_aligned`); E2E con `MatchResult` `5.15 / 5.84 ms` y `8.13 / 8.89 ms` (firma), `5.77 / 6.35 ms` y `7.79 / 9.16 ms` (LFC).
     - **Modo B (Stage 2 `stage2_xsum_n150` sobre todo $M$ vía `mmap`, núcleo `search_core`):** firma discreta `20.36 / 22.53 ms` (`tahoe_solid`) y `28.27 / 30.78 ms` (`k562_aligned`); mapa LFC `20.82 / 22.44 ms` (`tahoe_solid`) y `22.91 / 25.67 ms` (`k562_aligned`); E2E `22.59 / 27.37 ms` y `24.70 / 28.38 ms` (firma), `22.50 / 24.95 ms` y `25.24 / 28.62 ms` (LFC).
     - **Modo A indexado (caliente, `stage1_row` memoizado):** `stage1_xsum_n100` núcleo `7.60 / 9.60 ms` (`tahoe_solid`) y `9.01 / 10.67 ms` (`k562_aligned`, `modalities=("small_molecule",)`), `stage1_xsum_n150` núcleo `8.79 / 10.04 ms` (`tahoe_solid`) y `11.47 / 14.01 ms` (`k562_aligned`); E2E `stage1_xsum_n150` caliente `9.63 / 10.47 ms` (`tahoe_solid`) y `12.04 / 13.87 ms` (`k562_aligned`); E2E en frío sin caché `stage1_row` `23.02 / 24.77 ms` (`tahoe_solid`) y `28.66 / 31.87 ms` (`k562_aligned`).
     - **Modo C (`target_modulators`, diana única y multi-diana):** núcleo `2.39–2.66 ms` P50 / `2.75–2.94 ms` P95 (`tahoe_solid`, `EGFR`/`GPNMB`) y `2.76–2.82 ms` P50 / `3.00–3.09 ms` P95 (`k562_aligned`, `MYC`/`HBG2`); E2E `2.88–3.35 ms` P50 / `3.39–4.09 ms` P95. Todos los modos operan holgadamente por debajo del tope DoD de `50 ms`.
   - *(Las ecuaciones y derivaciones estadísticas se detallan en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)).*

---

### 3.5 `phenocel.enrichment` — Cliente Fino de Contexto Biológico

`phenocel.enrichment` (`client.py`, `cache.py`) aporta contexto biológico accionable sin requerir claves API, sin importar `phenocel.index`/`scoring`/`inference` ni duplicar servidores biomédicos generales:

- **Transporte, degradación elegante y política de red:** `EnrichmentClient` usa `httpx.AsyncClient` con *timeouts* estrictos (`Timeout(10.0, connect=5.0)`), espaciado por host (`min_interval_s = 0.34 s`, $\le 3\text{ req/s}$), `User-Agent` genérico `phenocel/<ver> (research-use-only; python-httpx/<v>)` (sin datos personales) y cero reintentos automáticos. Nunca lanza excepciones de red/HTTP/JSON: degrada de forma determinista al conjunto de estados `EnrichmentStatus = Literal["ok", "cached", "skipped_empty", "offline", "timeout", "rate_limited", "http_error", "invalid_response"]` (rechazando estrictamente `NaN`/`Infinity`). Entradas vacías devuelven `skipped_empty` con 0 llamadas HTTP y sin tocar disco.
- **Caché SQLite segura en Windows (`EnrichmentCache`):** ubicada en `$PHENOCEL_CACHE_DIR/enrichment_cache.sqlite` (por defecto `~/.cache/phenocel/enrichment_cache.sqlite`) con **TTL de 30 días**, clave SHA-256 canónica independiente del orden y mayúsculas de los genes, inicialización *lazy* (cero archivos creados al importar o inicializar; solo en el primer `set()`), `contextlib.closing(sqlite3.connect(...))` y `PRAGMA journal_mode=DELETE` para liberar *handles* inmediatamente en Windows. **Solo se cachean respuestas con `status == "ok"`** (los hits devuelven `status="cached"`, `from_cache=True`).
- **Fuentes integradas (endpoints verificados sin API key):**
  1. **Enrichr:** `POST https://maayanlab.cloud/Enrichr/addList` (multipart; parseado explícito con `json.loads(resp.text)` por devolver `Content-Type: text/html`) + `GET https://maayanlab.cloud/Enrichr/enrich` (librería por defecto `MSigDB_Hallmark_2020`, filas de 9 campos).
  2. **g:Profiler:** `POST https://biit.cs.ut.ee/gprofiler/api/gost/profile/` (`significance_threshold_method="g_SCS"`, `sources=("GO:BP", "KEGG", "REAC", "WP")`, `domain_scope="annotated"` por defecto o `"custom"` opcional, registrando `meta.version`).
  3. **Europe PMC:** `GET https://www.ebi.ac.uk/europepmc/webservices/rest/search` (`format=json`, `resultType=lite`, registrando `version` y `hitCount`; `pmid` poblado estrictamente solo cuando `source == "MED"`).
  4. **Metadatos locales del Broad Drug Repurposing Hub:** provistos al consumidor desde `metadata.parquet` (vía `phenocel.index` en la capa de ensamblado `mcp`/`cli`), con latencia cero y disponibilidad offline.
- **Aviso de privacidad y frontera de no-duplicación:** Invocar `EnrichmentClient` envía símbolos génicos o términos de búsqueda a servicios públicos de terceros (Enrichr persiste las listas enviadas); nunca ocurre automáticamente en el cribado offline y cada resultado incluye `THIRD_PARTY_PRIVACY_NOTICE`. PhenoCel **no** implementa conectores de ensayos clínicos (ClinicalTrials.gov), variantes oncológicas (ClinVar/cBioPortal/OncoKB), patentes ni ontologías exhaustivas, componiéndose nativamente junto a **BioMCP** y **Biomni/ToolUniverse**.

---

### 3.6 `phenocel.mcp`, CLI y Reportes (`phenocel.reports`)

#### 3.6.1 Servidor `phenocel-mcp` (FastMCP), Servicio Compartido y CLI (`Typer`)

La lógica de ensamblado reside en `PhenoCelService` (`src/phenocel/mcp/service.py`, **cero import de `fastmcp`**) y es compartida por `phenocel.mcp.server` (FastMCP con importación estrictamente *lazy* de `fastmcp`), `phenocel.cli` (`Typer`, 6 comandos raíz canónicos `search`, `reverse`, `target`, `simulate`, `serve-mcp`, `export-report` + subgrupo ligero `index status|pull`) y `app/api.py` (`PhenoCel Spatial Atlas`), exponiendo el método público de solo lectura `get_context_index(context_id: ContextId) -> ContextIndex` para reutilizar los índices residentes en memoria sin duplicar buffers ni acoplarse a APIs privadas.

El servidor `phenocel-mcp` soporta dos transportes configurables (`show_banner=False` por defecto para preservar `stdout` limpio):
- **`stdio`** (predeterminado): integración directa sin puertos abiertos para Claude Desktop, Cursor y agentes locales.
- **`streamable-http`**: aplicación ASGI Starlette (`create_http_app(..., path="/mcp")`) para pipelines multi-agente y entornos notebook/cloud.

##### Herramientas MCP (6 Tools Exactas)

| Herramienta MCP | Modo / Propósito | Requisito GPU | Entradas principales | Salida estructurada (Pydantic v2) |
| :--- | :--- | :---: | :--- | :--- |
| `search_phenocopies` | **Modo A:** miméticos y antagonistas cross-modalidad (CRISPR → fármaco o fármaco → fármaco) | Zero-GPU | `gene_symbol` o `perturbation_id`, `context_id` (`k562_aligned` por defecto), `direction` (`mimic`\|`reverse`), `top_k`, filtros clínicos/toxicidad | `ScreeningResponse` (`results`, `candidate_diagnostics` con `smiles_canonical`/`inchikey`, `diagnostics`, `provenance`, aviso RUO) |
| `reverse_disease_signature` | **Modo B:** reversión de firma transcriptómica de enfermedad (listas Up/Down o mapa `{gene: lfc}`) | Zero-GPU | `up_genes`, `down_genes` o `lfc_map`, `context_id` (`tahoe_solid` por defecto), `top_k`, filtros clínicos/toxicidad | `ScreeningResponse` (incluye cobertura, `aggravated_genes_*`, `ToxicityAlert`, `provenance` incluso si `results == []`) |
| `find_target_modulators` | **Modo C:** compuestos que suban o bajen uno o varios genes diana con control de especificidad | Zero-GPU | `target_genes`, `direction` (`up`\|`down`), `context_id`, `min_specificity`, `exclude_high_toxicity`, `top_k` | `ScreeningResponse` con `target_basal_summaries` (rango LFC Zero-GPU + alerta basal/soft-clamp `n_negative_lfc_rows == 0`) y `target_details` |
| `simulate_perturbation` | Simulación *in silico* on-demand (SMILES nuevo, CRISPR knockdown o combinación) + búsqueda opcional contra índice con paridad 1:1 frente a `DualSpaceScorer.indexed_query` (pesos continuos `w_bar` + `float16 -> float64` `robust_zscore`) | Live (`RemoteHTTP` o `LocalGPU`) | `spec: PerturbationSpec`, `n_repeats`, `search_index: bool`, `search_direction`, `top_k` | `SimulationResponse` (`prediction: PerturbationPrediction`, `search_results: ScreeningResponse \| None`, `cache_hits`/`cache_misses`, `warnings`, aviso RUO) |
| `explain_match` | Explicación biológica profunda de un par consulta–candidato (con guarda de autopar y modo offline determinista sin HTTP) | Zero-GPU (+ red opcional) | `candidate_id`, `context_id`, exactamente una fuente entre `gene_symbol` / `perturbation_id` / `up_genes`+`down_genes` / `lfc_map`, `enrichment_provider`, `include_literature` | `ExplainMatchResponse` (genes *leading-edge*, `broad_hub_metadata` con `smiles_canonical`/`inchikey`, rutas Enrichr/g:Profiler, citas Europe PMC, `ToxicityAlert`, `third_party_privacy_notice`, `provenance`) |
| `export_report` | Exportación de informe HTML autocontenido portable (`phenocel.reports.html_export.render_html_report` vía protocolo `ReportRenderer`) | Zero-GPU | `payload` (`ScreeningResponse`/`SimulationResponse`/`Sequence[MatchResult]`), `output_path`, `title`, `explanation` opcional | `ExportReportResponse` (`output_path`, `title`, `n_results`, `context_id`, `provenance_summary`, `warnings`, aviso RUO) |

##### Recursos MCP (`list_resources` vs `list_resource_templates`)

| Tipo MCP | URI / Plantilla | MIME | Contenido expuesto |
| :--- | :--- | :---: | :--- |
| **Static Resource** | `phenocel://indices/catalog` | `application/json` | Inventario de índices (`tahoe_solid`, `k562_aligned`), completitud local, anclas SHA-256 fijadas y estado de integridad. |
| **Resource Template** | `phenocel://contexts/{context_id}/metadata` | `application/json` | Metadatos técnicos compactos del contexto (linaje, escala UMI, contratos Stage 1/2, panel Szalai, umbrales de guardrails; omite la lista completa de ~19,720 genes para no inflar la ventana de contexto del agente). |
| **Static Doc Resource** | `phenocel://docs/contexts` | `text/markdown` | Guía de contextos alineados (`tahoe_solid` vs `k562_aligned`, `12,142 -> 1,543` UMIs sobre `shared_18127`, ablación `17.2x` y verificación multi-línea). |
| **Static Doc Resource** | `phenocel://docs/interpretation-guardrails` | `text/markdown` | Techo `~49%`, `in_distribution` vs `zero_shot_OOD`, $\tau$ empírico, Szalai `Z=2.0/3.0`, promiscuidad `0.15`, asimetría `XSum`/`XCos` en firmas cortas, soft-clamp basal `0.0`, política Gate 5 (`nf4`/`int8`/`bf16`) y dominio biológico validado en S3C (`mean_expr >= 0.10`, MoAs intracelulares vs GPCR/anti-infecciosos, `stage2_l2_norm` y divulgación simétrica frente a `SigCom LINCS`). |
| **Static Doc Resource** | `phenocel://docs/biomcp-recipes` | `text/markdown` | Recetas composables para encadenar `phenocel-mcp` con **BioMCP** y **Biomni / ToolUniverse** sin duplicar gateways clínicos. |

#### 3.6.2 Composición con BioMCP y ToolUniverse

El servidor `phenocel-mcp` devuelve identificadores normalizados (símbolos **HGNC** en mayúsculas, nombres canónicos de fármacos, SMILES canónicos, `InChIKey` y PMIDs estrictamente cuando Europe PMC `source == "MED"`) para encadenarse sin adaptadores adicionales con **BioMCP** o **ToolUniverse**:
- **Ejecución aislada (`uvx`):** `uvx --from biomcp-python==0.7.3 biomcp run` (`36` tools y `2` recursos `biomcp://instructions.md`, `biomcp://researcher.md`), **nunca** instalado dentro del entorno core Zero-PyTorch de PhenoCel. Bajo `fastmcp==4.2.6`, el sondeo inicial `server/discover` emite un `WARNING` Pydantic inocuo en `stderr` de `biomcp-python==0.7.3` y la sesión continúa con normalidad.
- **Prerrequisito y herramientas verificadas en vivo (`benchmarks/s4b_mcp_biomcp_e2e.json`):** iniciar siempre con `biomcp:think(...)` (declarado obligatorio en `biomcp://instructions.md`), encadenando hacia `gene_getter(gene_id_or_symbol)`, `drug_getter(drug_id_or_name)` *(devuelve IDs DrugBank/ChEMBL/PubChem/ChEBI desde MyChem.info; en `0.7.3` su resumen Markdown omite el string literal `InChIKey`, por lo que se conserva el `inchikey` de PhenoCel para cruces químicos)*, `trial_searcher(conditions, interventions, ...)`, `openfda_approval_searcher(drug, ...)`, `article_getter(pmid)` / `article_searcher(...)` y `variant_searcher(...)`. El recurso `phenocel://docs/biomcp-recipes` incluye el snippet JSON `mcpServers` listo para `claude_desktop_config.json`, `.cursor/mcp.json` y T3 Code.

#### 3.6.3 Exportador HTML Autocontenido (`phenocel.reports`)

Implementado 100% en **stdlib Python + `phenocel.schemas`** (cero `jinja2`, `numpy`, `httpx`, `torch` ni módulos de red stdlib; **no** importado desde `src/phenocel/__init__.py`) en `src/phenocel/reports/html_export.py` (`render_html_report`, `build_html_report`, `build_stringdb_url`, `STRINGDB_SPECIES_HUMAN = 9606`, `STRINGDB_MAX_GENES = 20`):
- **Compatibilidad contravariante con `ReportRenderer` (`mypy --strict`):** acepta `ScreeningResponse | SimulationResponse | Sequence[MatchResult]` (incl. `results == []` y `[]` crudo), `output_path: Path | str`, `title: str = "PhenoCel Screening Report"` y `explanation: ExplainMatchResponse | None = None`, creando directorios padre y escribiendo UTF-8 con finales de línea LF (`newline="\n"`).
- **Autocontención offline y seguridad anti-XSS:** documento HTML5 único con CSS embebido (`@media print`), gráficos `<svg>` inline accesibles (`role="img"`, `<title>`, `<desc>` — sin `xmlns="http://..."` externo) y JS vanilla progresivo que filtra/ordena leyendo atributos `data-*` vía `textContent`/`appendChild` (**cero `innerHTML`**, cero JSON interpolado en `<script>`, 100% legible sin JS). Todo texto dinámico pasa por `html.escape(..., quote=True)` y todo `<a target="_blank" rel="noopener noreferrer">` saliente se valida con `_safe_https_url` (`https://` estricto; PubMed solo si `source == "MED"` y PMID numérico `^\d{1,12}$`; Europe PMC y DOI normalizados).
- **Guardrails, semántica direccional y preservación `zero_shot_OOD` (`NOTE-7`):** banner visible **Research-Use-Only**, tarjetas completas de `ProvenanceBlock`, panel de diagnósticos y expresión basal Modo C (`target_basal_summaries` con alerta ante `n_negative_lfc_rows == 0` o `basal_mean_expr < 0.10`), tabla con métricas duales, badges `ToxicityAlert` (`none`/`moderate`/`high`, `Z`, `stress_genes_triggered`) y `promiscuity_score` (`>= 0.15`), semántica direccional explícita en Modo B (`tau < 0` más negativo = mayor reversión; genes revertidos `Rescued ↑`/`Suppressed ↓` vs `Aggravated`), bloque primario `zero_shot_OOD` destacado para `SimulationResponse` separado de `search_results` (`in_distribution`, mostrando ambos `ProvenanceBlock`), dossier `ExplainMatchResponse` con `context_id`/`provenance` propios y aviso no bloqueante si difiere del contexto/lista principal, y pie metodológico con trazabilidad 1:1 a `benchmarks/results_v0.1.json` (techo `~49%`, verificación multi-línea `17.2×`, dominio S3C y divulgación simétrica frente a `SigCom LINCS`).
- **Enlaces profundos preconstruidos a STRING-db:** `https://string-db.org/cgi/network?identifiers=GENE1%0dGENE2&species=9606&caller_identity=phenocel` (símbolos HGNC normalizados, deduplicados, codificados con `%0d` y acotados a top `20` genes).

---

### 3.7 `app/` — Aplicación Web Dedicada Zero-GPU (`PhenoCel Spatial Atlas`)

La superficie web (`app/`) está estrictamente desacoplada del paquete core `src/phenocel/` (cero imports desde `src/phenocel/`, cero PyTorch, cero bases de datos vectoriales, cero cuentas/sesiones persistentes) y reutiliza el 100% de la lógica científica verificada:

1. **Backend HTTP fino (`app/api.py`, `FastAPI`):**
   - Envuelve directamente una instancia compartida de `PhenoCelService` (índices `tahoe_solid` y `k562_aligned` residentes en CPU vía `get_context_index()`, `<300 MiB` RAM combinada, con cierre `await service.aclose()` seguro en Windows) y `phenocel.reports.html_export.build_html_report` (renderizado estrictamente **en memoria**, sin archivos temporales en disco ni superficie de *path traversal*, con límite streaming `<= 2 MiB` en `POST /api/export-html`).
   - Expone 8 endpoints HTTP *stateless* (`GET /api/health` con degradación controlada si faltan índices y la descarga remota está deshabilitada mediante `offline=True` / `PHENOCEL_OFFLINE=1` o `PHENOCEL_INDEX_REPO_ID` en modo opt-out, `GET /api/catalog/{context_id}` [metadatos compactos + coordenadas 3D precomputadas], `POST /api/search`, `POST /api/reverse` [con proyección transparente `disease_pole` por conectividad + chequeo *cross-lineage* opcional], `POST /api/target` [con `decision_cube` mono-decodificador `is_eligible_modality` y `x_zero_norm`], `POST /api/explain` [con `gene_constellation` + `build_stringdb_url`], `POST /api/export-html` y `GET /api/benchmarks` sirviendo el resumen auditable 1:1 de `benchmarks/results_v0.1.json` + presets de las 7 cohortes `CREEDS/GEO`).
   - Preserva íntegramente los esquemas Pydantic v2 (`ScreeningResponse`, `ExplainMatchResponse`), `ProvenanceBlock`, `ToxicityAlert`, alertas de *soft-clamp* basal en Modo C y el aviso *Research-Use-Only* sin duplicar ninguna ecuación de scoring ni exponer proxies SSRF de simulación GPU.
2. **Coordenadas 3D precomputadas en CPU (`scripts/build_spatial_embeddings.py`):**
   - Calcula una sola vez en CPU (`umap-learn==0.6.0` efímero con semilla `42` sobre SVD dual `96-D` Stage 1 `0.65` + Stage 2 robust-Z `0.35`, con auditoría A4 de centrado intra-modalidad en `k562_aligned`) dos artefactos JSON compactos en `app/data/spatial_v0.1/` (`tahoe_solid`: `212.2 KiB`; `k562_aligned`: `236.1 KiB`, excluidos de la wheel Python `src/phenocel/`), anclados a `source_manifest_sha256` y cargados en `<20 ms`.
   - **Invariante de integridad:** los 5 artefactos congelados con ancla SHA-256 de `v0.1` (`manifest.json`, `metadata.parquet`, `stage1_ranks.npz`, `stage2_lfc.npy`, `null_distributions.npz`) permanecen bit-a-bit intactos.
3. **Frontend contemporáneo (`app/web/`, `React + TypeScript + Vite + Tailwind CSS`):**
   - **Sistema de diseño *computational editorial* (anti-cliché IA):** tokens CSS duales para **`Gallery Stone`** (`--bg: #F7F7F4`, `--surface: #FFFFFF`, `--ink: #0F0F10`, por defecto para capturas limpias de publicación) y **`Obsidian`** (`--bg: #0A0A0B`, `--surface: #121214`, `--ink: #F3F3EF`, grafito mate puro sin tinte azul ni morado). Disciplina monocroma con un único acento biológico (**verde clorofila** `#0A7F5A` / `#2DD4A0`) y **bermellón clínico** (`#D12E26` / `#F25C54`) reservado exclusivamente para citotoxicidad Szalai y polo de enfermedad.
   - ***Progressive Disclosure* en 3 capas:** lienzo 3D a sangre completa + barra superior mínima + Command Palette (`⌘K`) + índice rankeado derecho en Capa 1; *Slide-Over Monograph Dossier* bajo demanda en Capa 2 (química 2D/3D, genes *leading-edge*, Enrichr/Europe PMC/STRING-db, guardrails, Copy CLI/Python/MCP y descarga HTML); vistas despejadas de Constelación 3D de Genes y Monografía de Benchmarks en Capa 3.
4. **Capa de animaciones premium (`motion` / `framer-motion`):**
   - Física basada en **muelles críticamente amortiguados** (`type: "spring", stiffness: 320, damping: 32, mass: 0.8`) y curvas *expo-out* (`[0.19, 1, 0.22, 1]`) — cero rebotes artificiales.
   - `layoutId` compartido para transiciones de pestañas, paleta `⌘K` y **reordenación física fluida en vivo** de la lista de candidatos al activar filtros (`Safe only` / promiscuidad / fase clínica).
   - *Stagger* sutil (`20–25 ms`) en barras *leading-edge* y cifras de benchmarks, tipografía `tabular-nums` y respeto estricto de `prefers-reduced-motion`.
5. **Motor 3D escultórico a 60 fps (`Three.js` + `@react-three/fiber` + `@react-three/drei` + `maath`):**
   - **Renderizado instanciado diferenciado por morfología (1–2 *draw calls*):** `InstancedMesh` + shader GLSL mate personalizado (esferas geodésicas para los `2,763` fármacos y octaedros facetados para los `428` CRISPRi en `k562_aligned`, `1` *draw call* en `tahoe_solid`, `<0.5 ms`/frame a 60 fps), resolución Retina `dpr={[1, 2]}`, sombreado mate tipo microscopía/porcelana (luz cenital suave + *Fresnel rim* sutil, cero glow neón) y niebla de profundidad (*depth cueing*) acoplada al color de fondo activo.
   - **Coreografía de cámara:** `OrbitControls` con *damping* sedoso + *fly-to* interpolado (`maath/easing` *smooth-damp*) hacia el vecindario de consulta manteniendo el foco ligeramente descentrado a la izquierda; micro-deriva orbital en reposo que cede control inmediato al usuario.
   - **Morphing GPU y filtrado reactivo:** interpolación continua en el loop de render (`~700 ms`) entre el manifold UMAP 3D (Modos A/B) y el **Cubo de Decisión 3D** de Modo C (`X = Target LFC`, `Y = Especificidad off-target`, `Z = Estrés Szalai`), más atenuación de escala y opacidad en shader para nodos pan-tóxicos (`Szalai Z > 3.0`) al activar `Safe only`.
   - **Trayectorias y Constelación 3D de Genes:** curvas Bézier 3D reales (`CatmullRomCurve3` / `Line2`) con grosor calibrado y un único pulso sobrio recorriendo el match seleccionado; *cross-fade* hacia la Constelación 3D de Genes *Leading-Edge* (compuesto en el núcleo, Top-50 genes agrupados por dirección/estrés, etiquetas `<Html>` restringidas a los genes principales para evitar saturación).
6. **Química 2D/3D en cliente (cero carga en servidor):**
   - **`SmilesDrawer`** renderiza estructuras 2D limpias estilo *ChemDraw* de forma instantánea y 100% offline a partir de `smiles_canonical`.
   - **`3Dmol.js`** ofrece toggle interactivo a conformero 3D *ball-and-stick* mate bajo demanda descargando SDF 3D desde PubChem en el navegador (sin API keys, cacheado en memoria del cliente y con degradación transparente a 2D en modo offline o compuestos sin conformero 3D en PubChem).
7. **Despliegue portable y gratuito (`app/Dockerfile`):**
   - Un único `Dockerfile` multi-stage compila `app/web/` con Node/Vite y sirve los estáticos desde `FastAPI` (`uvicorn` en puerto `7860`), listo para **Hugging Face Spaces (Docker SDK, tier CPU gratuito 2 vCPU / 16 GB RAM)**, `docker run` local o cualquier hosting de contenedores, con *healthcheck* y descarga verificada de índices `v0.1` al arrancar.

---

## 4. Topología del Repositorio

```text
phenocel/
├── pyproject.toml                  # Metadatos PyPI, entrypoints (phenocel, phenocel-mcp), extras y sdist allowlist
├── README.md                       # Puerta de entrada publica (EN, GitHub + PyPI, tablas 1:1 de results_v0.1.json)
├── CHANGELOG.md                    # Registro publico Keep a Changelog (v0.1.0)
├── CITATION.cff                    # Metadatos de cita reproducibles (CFF 1.2.0)
├── LICENSE                         # Apache 2.0 (alineado con google/cellgemma-e4b)
├── docs/
│   ├── BENCHMARKS.md               # Monografia publica de validacion (EN, 1:1 con results_v0.1.json)
│   ├── MCP_AND_AGENTS.md           # Guia publica de phenocel-mcp + BioMCP 0.7.3 + zero-shot (EN)
│   ├── assets/                     # 4 capturas optimizadas (<300 KB c/u, excluidas de wheel y sdist)
│   ├── ARCHITECTURE.md             # Este documento (HOW)
│   ├── FUNCTIONAL_SPEC.md          # Personas, modos A/B/C, UX (WHAT/WHO)
│   ├── SCIENTIFIC_METHODOLOGY.md   # Fundamento bioinformatico y validacion (WHY)
│   ├── DEVELOPMENT_PLAN.md         # Roadmap y compuertas por dia (WHEN)
│   └── SESSION_LOG.md              # Bitacora viva de sesiones y Decision Gates cerrados
├── src/
│   └── phenocel/
│       ├── __init__.py             # API publica minima (re-exports lazy; cero torch/fastmcp)
│       ├── schemas.py              # Modelos Pydantic v2 (5 core S1A + 8 sobres S4A)
│       ├── cli.py                  # Entrypoint CLI (6 comandos raiz + subgrupo index)
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── prompt_builder.py   # Plantilla estricta Gemma 4 + kg_sentences + top-1000
│       │   ├── decoder_numpy.py    # NumPyExpressionDecoder (~25 lineas, safetensors.numpy)
│       │   ├── cache.py            # Cache SQLite determinista SHA-256 (Windows-safe DELETE)
│       │   ├── simulator.py        # ForwardSimulator (Stage 1 + Stage 2 + Szalai + prompt_sha256)
│       │   └── backends/
│       │       ├── __init__.py     # Exports de protocolo, factory y constantes Gate 5
│       │       ├── base.py         # Protocolo InferenceBackend, NullBackend, create_backend_from_env
│       │       ├── remote_http.py  # RemoteHTTPBackend (httpx -> Modal /health y /v1/generate_stage1)
│       │       └── local_hf.py     # LocalTransformersBackend (lazy torch/transformers + BNB_SKIP_MODULES)
│       ├── index/
│       │   ├── __init__.py
│       │   ├── registry.py         # Descarga lazy desde HF Datasets + ancla SHA-256
│       │   ├── store.py            # Carga de Parquet + CSC + mmap float16 + lazy nulls
│       │   └── alignment.py        # Utilidades de renormalizacion 12142.0 -> 1543.0 UMI
│       ├── scoring/
│       │   ├── __init__.py
│       │   ├── types.py            # Protocols estructurales (ScoringIndex) y dataclasses
│       │   ├── dual_space.py       # XSum, XCos (Stage 1 CSC) + Z-score/Spearman (Stage 2)
│       │   ├── calibration.py      # Calibracion tau vectorizada + percentil Modo C
│       │   ├── guardrails.py       # ToxicityAlert (Szalai), promiscuidad y target_specificity
│       │   └── results.py          # Constructores ProvenanceBlock y MatchResult (Pydantic v2)
│       ├── enrichment/
│       │   ├── __init__.py
│       │   ├── client.py           # httpx.AsyncClient para Enrichr/g:Profiler + Europe PMC
│       │   └── cache.py            # Cache SQLite TTL 30d (lazy, Windows-safe)
│       ├── reports/
│       │   ├── __init__.py
│       │   └── html_export.py      # Generador HTML autocontenido + enlaces STRING-db
│       └── mcp/
│           ├── __init__.py         # Exports sin import top-level de fastmcp
│           ├── service.py          # PhenoCelService compartido por MCP y CLI (cero fastmcp)
│           ├── resources.py        # Documentacion Markdown verificada (phenocel://docs/*)
│           └── server.py           # FastMCP lazy (6 tools + 4 static + 1 template; stdio/http)
├── scripts/
│   ├── smoke_test_modal.py         # Dia 1: validacion de serving Gemma4ForCausalLM y latencia
│   ├── curate_catalogs.py          # Dia 2: RDKit SMILES (Broad Hub) + interseccion kg_sentences
│   ├── run_benchmarks.py           # S3B: Benchmarks 1 & 2 (CPU), calibracion S3A y consolidacion
│   ├── run_s3c_external_benchmarks.py # S3C: estratificacion B1, cara a cara SigCom LINCS y Benchmark 4 Modo B
│   ├── benchmark_quantization.py   # S3B / Gate 5: bf16 vs int8/nf4 (PDS, DES, RBO, PLE bf16)
│   ├── benchmark_scoring_latency.py # S3A: micro-benchmark CPU de latencia y memoria RAM
│   ├── build_index_modal.py        # Pipeline offline distribuido en Modal -> HF Datasets
│   ├── build_null_distributions.py # Matriz nula empirica all-vs-all (Q=301) + Szalai
│   ├── serve_modal_endpoint.py     # Despliegue opcional del endpoint HTTP serverless
│   ├── verify_s4b_mcp_e2e.py       # S4B: validacion E2E real MCP (stdio + HTTP TCP + CLI + BioMCP)
│   ├── build_spatial_embeddings.py # S5A: precomputo CPU de coordenadas 3D (UMAP/PaCMAP, ~200 KB)
│   └── deploy_hf_space.py          # S5B: staging determinista y deploy a HF Spaces (Docker SDK)
├── benchmarks/
│   ├── results_v0.1.json           # Evidencia cientifica canonica consolidada (B1+estratos, B2+LINCS, calibracion, Gate 5, B4 Modo B)
│   ├── s1b_gates_1_2_3.json        # Resumen auditable Gates 1, 2 y 3 (serving Modal, k562_aligned, n_repeats/tokens)
│   ├── s2a_gate4_catalog_summary.json # Resumen auditable Gate 4 (curacion RDKit Broad Hub + CRISPRi K562)
│   ├── s2b_index_build_summary.json # Resumen auditable S2B (telemetria batch Modal e integridad de indices v0.1)
│   ├── s3a_scoring_latency.json    # Micro-benchmark CPU S3A (latencia P50/P95 y huella RAM)
│   ├── s3b_gate5_quantization.json # Resumen auditable Gate 5 (bf16 vs int8 vs nf4 en Modal L40S)
│   ├── s3c_mode_b_cohorts_v0.1.json # Fixture versionado: 7 cohortes humanas CREEDS/GEO + Open Targets 26.09 (CC-BY 4.0)
│   ├── s3c_stratification_modeb_lincs.json # Resumen auditable S3C (estratificacion B1, Modo A/B vs SigCom LINCS)
│   └── s4b_mcp_biomcp_e2e.json     # Resumen auditable S4B (E2E stdio + streamable-http TCP + CLI + BioMCP en vivo)
├── app/                            # S5A/S5B: PhenoCel Spatial Atlas (Zero-GPU, desacoplado del core)
│   ├── api.py                      # Backend FastAPI fino envolviendo PhenoCelService + render_html_report
│   ├── Dockerfile                  # Build multi-stage (Vite/React + FastAPI) para HF Spaces Docker CPU / local
│   ├── SPACE_README.md             # Tarjeta YAML (sdk: docker, app_port: 7860) para HF Spaces
│   ├── data/spatial_v0.1/          # Coordenadas 3D precomputadas en CPU (~212-236 KiB/contexto)
│   └── web/                        # Frontend React + TS + Tailwind + motion + Three.js/R3F + SmilesDrawer/3Dmol
└── tests/
    ├── unit/                       # Tests 100% Zero-GPU (PromptBuilder, NumPy decoder, scoring, cache)
    ├── integration/                # Tests MCP (stdio/http), mocks httpx (respx), export HTML
    └── fixtures/                   # Mini-indices sinteticos y snapshots de decodificadores 12 KB
```

---

## 5. Infraestructura de Cómputo (Modal Serverless)

**Modal** actúa como única infraestructura GPU externa del proyecto, eliminando servidores persistentes (auto-escalado a 0 € en inactividad) y aprovechando GPUs de 48–80 GB VRAM (**L40S / A100**) adecuadas para alojar `google/cellgemma-e4b` sin presión de memoria.

### Perfil de Hardware y Modelo Verificado (`config.json`)

- **Arquitectura:** `Gemma4ForCausalLM` (`model_type: "gemma4_text"`), 42 capas, 8B parámetros totales (~4.5B efectivos gracias a *Per-Layer Embeddings* con `vocab_size_per_layer_input=282240` y `hidden_size_per_layer_input=256`), `tie_word_embeddings=true`, `final_logit_softcapping=30.0`.
- **Atención híbrida:** 5 capas de `sliding_attention` (ventana 512) por cada capa `full_attention` (`head_dim=512`, `num_kv_shared_layers=18`, RoPE proporcional `0.25`), longitud máxima `131072` (entrenamiento/uso en contexto 16K).
- **Huella en `bfloat16`:** ~15.46 GB en pesos (`4.95 + 6.07 + 4.44 GB`). En una GPU L40S (48 GB) o A100 (80 GB) queda amplio margen (>30–60 GB) para *KV-cache* y *batching* concurrente.
- **Requisito de runtime:** `transformers_version: "5.18.0.dev0"` en `config.json`, lo que exige imágenes de contenedor fijadas con una versión de `transformers` (o motor de serving) verificada explícitamente contra `gemma4_text`.

### Dos Topologías de Despliegue en Modal

1. **Batch Offline Indexing (`scripts/build_index_modal.py`):**
   - Los pesos de `google/cellgemma-e4b` se descargan una única vez en un **Modal Volume** persistente para evitar descargas de 15.46 GB por contenedor.
   - El trabajo se reparte vía `Function.map()` en shards de perturbaciones; cada worker persiste resultados parciales (Stage 1 crudo por `prompt_sha256`) en el volumen antes de la fase de consolidación en CPU y publicación en Hugging Face Datasets.
2. **Live Inference Endpoint (`scripts/serve_modal_endpoint.py`, opcional):**
   - Expone una aplicación ASGI Starlette (`@modal.asgi_app()` y factory CPU-testeable `build_asgi_app()`) con dos rutas exactas para `RemoteHTTPBackend`:
     - `GET /health`: metadatos de servicio (`model_id`, `model_revision`, `quantization="bf16"`, `serving_engine="vllm==0.34.0"`, estado de autenticación y GPU).
     - `POST /v1/generate_stage1`: generación Stage 1 `+GENE`/`-GENE` protegida por autenticación *Bearer* fail-closed en tiempo constante (`hmac.compare_digest` contra `PHENOCEL_REMOTE_TOKEN`), validación estricta de plantilla Gemma 4 (sin `<|think|>` ni doble `<bos>`), límites de cuota por petición (`MAX_PROMPTS_PER_REQUEST=32`, `MAX_TOTAL_GENERATIONS_PER_REQUEST=64`) y sanitización JSON estricta.
   - Utiliza `@modal.enter()` sobre `NVIDIA L40S` (`vllm==0.34.0`, `transformers==5.22.2`) cargando pesos desde el Modal Volume `phenocel-hf-cache` (`/cache/hf/cellgemma-e4b`), con `scaledown_window=60` para coste cero en reposo. Stage 2 (`NumPyExpressionDecoder`) se ejecuta siempre en la máquina CPU cliente.

---

## 6. Decisiones Técnicas Abiertas (Compuertas Empíricas)

Los siguientes parámetros arquitectónicos y de despliegue se mantienen **explícitamente abiertos** por diseño. No se fijan de forma especulativa; cada uno se bloquea mediante evidencia empírica en las compuertas del plan de ejecución (ver [`DEVELOPMENT_PLAN.md`](./DEVELOPMENT_PLAN.md) y protocolos de medición en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)):

| # | Decisión abierta | Opciones candidatas | Compuerta empírica y criterio de cierre |
| :-: | :--- | :--- | :--- |
| **1** | **Motor de serving en Modal** | `vLLM` vs `SGLang` vs `transformers` *batched* | **`CLOSED (S1B)`** (`benchmarks/s1b_gates_1_2_3.json`): **`vllm==0.34.0`** (`transformers==5.22.2`, `torch==2.14.0+cu130`) en `NVIDIA L40S` (`99.995%` sintaxis / `99.990%` vocabulario válidos, `837 tok/s` en batch 32 y **`1,679 tok/s`** en S2B con `max_num_seqs=128` + prefix caching). `sglang==1.0.0` falló por `AmbiguousGlobalPerLayerAttributeError: 'head_dim'`. |
| **2** | **Capping de `max_new_tokens` y `n_repeats`** | `max_new_tokens` `< 8192` (p.ej. 1024–4096) y `n_repeats` (3 vs 5 vs 10) | **`CLOSED (S1B)`** (`benchmarks/s1b_gates_1_2_3.json`): **`max_new_tokens=4096`** (`Top-50 RBO_0.9=0.9945`, `Top-150 Jaccard=0.9911`, recortando el `56.7%` de bucles tardíos de cola) y **`n_repeats=5`** (`w_bar Pearson=0.960` inc / `0.846` disjunto `5v5`). |
| **3** | **Concentración estándar y estrategia de `k562_aligned`** | `0.5 uM` vs `1.0 uM`; `k562` renormalizado + `tahoe` vs `sciplex` | **`CLOSED (S1B)`** (`benchmarks/s1b_gates_1_2_3.json`): **`tahoe_renorm @ 0.5 uM`** (`12142.0 -> 1543.0` UMIs sobre `18,127` genes compartidos, `99.87%` masa UMI, `MRR_4_queries=0.3958`, `distractor_mean_z=0.909`). |
| **4** | **Recuento exacto de perturbaciones v0.1** | Tamaño final del catálogo de fármacos y genes CRISPR | **`CLOSED (S2A)`** (`benchmarks/s2a_gate4_catalog_summary.json`): **`2,763` fármacos** (`2,759 core_clinical` + `4 benchmark_anchor`) y **`428` genes CRISPRi** (`5,954` perturbaciones × `5` réplicas = `29,770` generaciones, `100%` controles positivos). |
| **5** | **Configuración segura de cuantización local** | `bf16` vs `8-bit` vs `4-bit NF4` (siempre manteniendo `lm_head`, embeddings y las 85 proyecciones PLE en `bfloat16`) | **`CLOSED (S3B)`** (`benchmarks/s3b_gate5_quantization.json`, `benchmarks/results_v0.1.json`): en `temperature=0.7, n=2`, el techo `bf16` vs `bf16` marca `RBO_0.9=0.4778` (`< 0.75` literal), pero por retención relativa (`>=90%` del techo `bf16` en PDS, RBO y $\Delta$-Spearman) aprueban `int8` y `nf4`. Política cerrada: **`nf4`** (`9.02 GB` VRAM, `1.15×` más rápido que `bf16` en sonda decode de 32 pasos; `175` vs `216–233 tok/s` en corrida completa de 4,096 tok) como cuantización local por defecto para moléculas pequeñas en GPU 12–16 GB con `BNB_SKIP_MODULES` obligatorio y `precision_warning` (advertencia explícita en cabeza ordinal CRISPRi); **`int8`** (`10.78 GB`, `2.88×` más lento) para máxima fidelidad local en CRISPRi (`greedy ABL1 RBO=0.848` vs `0.254` en `nf4`); **`bf16`** (`14.40 GB`) en GPU $\ge 24\text{ GB}$ o Modal Remote HTTP para publicaciones y `<12 GB`. `bitsandbytes>=0.45` añadido a `[inference-local]`. |
| **6** | **Nombre definitivo en PyPI y arquitectura HTML/UI** | `phenocel` vs `phenocell`; motor HTML / Web App Zero-GPU | **Parcialmente cerrado (pre-S5A) / Gate 6 pendiente en S5B:** exportador HTML cerrado en S4B en **stdlib Python puro** (cero Jinja2/CDN); dirección web cerrada como **`PhenoCel Spatial Atlas`** (`FastAPI + React/TS/Tailwind + motion + @react-three/fiber + SmilesDrawer/3Dmol` en Docker CPU para HF Spaces, ver §3.7). Pendiente en **S5B (Gate 6)** confirmar disponibilidad en PyPI antes de fijar `[project].name` en `pyproject.toml`. |
