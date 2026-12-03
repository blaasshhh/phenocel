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
| `[inference-local]` | `pip install "phenocel[inference-local]"` | `torch`, `transformers` (con soporte `Gemma4ForCausalLM`), `accelerate`, cuantización opcional | Ejecución local de `google/cellgemma-e4b` en GPU propia |
| `[batch]` | `pip install "phenocel[batch]"` | `modal`, `rdkit`, `pandas`, `datasets`, `tqdm` | Pipelines offline de curación e indexación masiva en Modal |
| `[ui]` | `pip install "phenocel[ui]"` | `streamlit`, `plotly` | Interfaz exploratoria web opcional (`app/`) |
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

#### 3.2.3 Protocolo `InferenceBackend` y Adaptadores

Todos los motores Stage 1 implementan una interfaz mínima asíncrona (`generate_stage1(prompt: str, params: SamplingParams) -> list[str]`):

1. **`NullBackend` (por defecto en modo Zero-GPU):** no ejecuta generación. Permite operar el 100% de las búsquedas sobre índices precomputados; si el usuario invoca `simulate_perturbation`, lanza `BackendUnavailableError` con instrucciones accionables para configurar `PHENOCEL_REMOTE_URL` o instalar `phenocel[inference-local]`.
2. **`RemoteHTTPBackend`:** cliente `httpx.AsyncClient` con reintentos exponenciales y *timeouts* conscientes de *cold-start* contra el endpoint serverless en Modal. Transmite únicamente el prompt ya construido por `PromptBuilder` (y parámetros `temperature=0.7`, `max_new_tokens`, `n_repeats`) y recibe cadenas crudas `+GENE`/`-GENE`; Stage 2 se ejecuta siempre localmente con `NumPyExpressionDecoder`, manteniendo ligero el payload de red.
3. **`LocalTransformersBackend`:** ejecuta `lazy import` de `torch` y `transformers` dentro del constructor/método de carga. Carga `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `bfloat16` o cuantización aprobada tras el Día 3) y aplica la configuración oficial de muestreo (`do_sample=True`, `temperature=0.7`, `eos_token_id=[eos_id, eot_id]`).

#### 3.2.4 Caché SQLite Determinista (SHA-256)

Ubicada en `~/.cache/phenocel/inference_cache.sqlite` (modo WAL). Cada invocación de Stage 1 se indexa por clave primaria:

```text
cache_key = SHA-256(
    model_id | model_revision | quantization | prompt_utf8 | temperature | max_new_tokens | repeat_index
)
```

Almacena los tokens Stage 1 crudos, latencia, `backend_type` y metadatos de procedencia. Evita re-incurrir en costes de GPU o latencia de red ante consultas repetidas en sesiones CLI o agentes MCP.

---

### 3.3 `phenocel.index` — Índices Locales, Contextos Alineados y Pipeline Offline

#### 3.3.1 Descarga Lazy y Gestión Local

Los índices se publican en Hugging Face Datasets con versionado semántico (`v0.1`, etc.). Al instanciar un `ContextIndex(context_id)`, `phenocel.index` comprueba `~/.cache/phenocel/indices/<version>/<context_id>/`. Si falta algún archivo, lo descarga de forma perezosa mediante `huggingface_hub`, verifica su SHA-256 contra `manifest.json` y permite ejecución 100% offline en invocaciones posteriores.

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

**Presupuesto real medido en RAM y latencia (`--stage verify`, `mmap_mode="r"` en `stage2_lfc.npy`):**
- **`tahoe_solid`:** carga fría **`0.280 s`** (`< 2.0 s`), buffers en RAM **`47.37 MiB`** (`rss_delta = 66.99 MiB`, `<= 150 MiB`).
- **`k562_aligned`:** carga fría **`0.526 s`** (`< 2.0 s`), buffers en RAM **`116.48 MiB`** (`rss_delta = 120.19 MiB`, `<= 150 MiB`).

#### 3.3.4 Pipeline Offline de Indexación (`scripts/`)

El pipeline batch se ejecuta en Modal y desacopla cuatro fases idempotentes:
1. **Curación y alineación:** canonicalización SMILES con RDKit (Broad Drug Repurposing Hub), filtrado de genes diana contra `kg_sentences.json` (COSMIC/OpenTargets), y preparación de células control (`tahoe_solid` y `k562_aligned`).
2. **Inferencia Stage 1 distribuida:** particionado en lotes sobre workers GPU en Modal con persistencia incremental en un **Modal Volume** indexado por `prompt_sha256` (tolerante a reinicios o *preemption*).
3. **Reconstrucción Stage 2 y estadísticas globales:** ejecución en CPU con `NumPyExpressionDecoder`, agregación sobre `n_repeats`, cálculo de `viability_stress_score` y norma $L_2$ off-target, y construcción de la matriz biológica real *all-vs-all* para `null_distributions.npz`.
4. **Empaquetado y publicación:** generación de `manifest.json` con hashes SHA-256, validación de integridad de esquemas y subida versionada a Hugging Face Datasets.

---

### 3.4 `phenocel.scoring` — Motor Vectorizado en Espacio Dual

`DualSpaceScorer` opera íntegramente sobre vistas NumPy/SciPy en memoria sin asignaciones dinámicas costosas por candidato, completando una búsqueda sobre $M \approx 2{,}000\text{--}5{,}000$ perturbaciones en **`<10 ms`** en CPU:

1. **Interfaz de Espacio Primario (Stage 1, invariante al ensayo):**
   - Acepta firmas discretas ordenadas (`up_genes`, `down_genes`) o el vector disperso de una perturbación simulada/indexada.
   - Construye el vector de consulta con pesos $w_r = \pm 1 / \log_2(r + 1)$ sobre los Top-$N$ genes ($N \approx 100\text{--}150$) y ejecuta una multiplicación dispersa `csr_matrix @ q` para calcular `XSum` y `XCos` en una sola pasada BLAS/SciPy.
2. **Interfaz de Espacio Secundario (Stage 2, continuo):**
   - Acepta vectores LFC continuos (procedentes de `NumPyExpressionDecoder` o de archivos externos de RNA-seq/hospital/publicación).
   - Intersecta el vocabulario HGNC con `manifest.json`, aplica estandarización robusta (mediana/MAD) y evalúa `XSum`, `XCos` y correlación de Spearman $\rho$ de forma vectorizada.
3. **Calibración $\tau$ Empírica y Promiscuidad:**
   - Proyecta las puntuaciones crudas sobre las distribuciones preordenadas en `null_distributions.npz` (derivadas del catálogo biológico real *all-vs-all*, nunca ruido gaussiano sintético) mediante `np.searchsorted`, produciendo `tau_score` en `[-100, +100]` y exponiendo el `promiscuity_score` precomputado del candidato.
4. **Guardrails de Viabilidad y Especificidad:**
   - Expone `viability_stress_score` para generar automáticamente el bloque `ToxicityAlert` (detectando firmas pan-tóxicas o de muerte celular inespecífica) y `target_specificity_score` (relación señal sobre diana frente a carga off-target $L_2$ en Modo C).
   - *(Las ecuaciones, umbrales y derivaciones estadísticas se detallan en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)).*

---

### 3.5 `phenocel.enrichment` — Cliente Fino de Contexto Biológico

`phenocel.enrichment` aporta contexto biológico accionable sin requerir claves API ni duplicar servidores biomédicos generales:

- **Transporte y caché:** `httpx.AsyncClient` con *timeouts* estrictos (degradación elegante si no hay red) respaldado por `~/.cache/phenocel/enrichment_cache.sqlite` con **TTL de 30 días** por clave de consulta normalizada.
- **Fuentes integradas:**
  1. **Enrichr / g:Profiler:** análisis de sobrerrepresentación de rutas sobre `matched_genes_up` y `matched_genes_down` de un match.
  2. **Europe PMC:** consulta acotada de literatura abierta (PMIDs, título, año) para co-menciones fármaco–diana/enfermedad.
  3. **Metadatos locales del Broad Drug Repurposing Hub:** lectura directa desde `metadata.parquet` (MoA, fase clínica, dianas conocidas) con latencia cero y disponibilidad offline.
- **Frontera explícita de no-duplicación:** PhenoCel **no** implementa conectores de ensayos clínicos (ClinicalTrials.gov), variantes oncológicas (ClinVar/cBioPortal/OncoKB), patentes ni ontologías exhaustivas. Esas capacidades se componen de forma nativa a nivel de agente junto a **BioMCP** y **Biomni/ToolUniverse**.

---

### 3.6 `phenocel.mcp`, CLI y Reportes (`phenocel.reports`)

#### 3.6.1 Servidor `phenocel-mcp` (FastMCP)

Expone las capacidades de PhenoCel mediante **FastMCP** con dos modos de transporte configurables:
- **`stdio`** (predeterminado): integración directa sin puertos abiertos para Claude Desktop, Cursor y agentes locales.
- **`streamable-http`**: despliegue remoto o compartido para pipelines multi-agente y entornos notebook/cloud.

##### Herramientas MCP (6 Tools)

| Herramienta MCP | Modo / Propósito | Requisito GPU | Entradas principales | Salida estructurada |
| :--- | :--- | :---: | :--- | :--- |
| `search_phenocopies` | **Modo A:** miméticos y antagonistas cross-modalidad (p.ej. CRISPR → fármaco) | Zero-GPU | `gene_symbol` o `perturbation_id`, `context_id` (`k562_aligned` por defecto), `direction` (`mimic`\|`reverse`), `top_k` | `list[MatchResult]` + `ProvenanceBlock` |
| `reverse_disease_signature` | **Modo B:** reversión de firma transcriptómica de enfermedad (listas Up/Down o mapa `{gene: lfc}`) | Zero-GPU | `up_genes`, `down_genes` o `lfc_map`, `context_id` (`tahoe_solid` por defecto), `top_k`, filtros clínicos | `list[MatchResult]` + `ToxicityAlert` |
| `find_target_modulators` | **Modo C:** compuestos que suban o bajen uno o varios genes diana con control de especificidad | Zero-GPU | `target_genes`, `direction` (`up`\|`down`), `context_id`, `min_specificity`, `exclude_high_toxicity`, `top_k` | `list[MatchResult]` ordenados por señal y especificidad |
| `simulate_perturbation` | Simulación *in silico* on-demand (SMILES nuevo, CRISPR knockdown o combinación) con búsqueda opcional contra índice | Live (`RemoteHTTP` o `LocalGPU`) | `PerturbationSpec`, `n_repeats`, `search_index: bool` | `PerturbationPrediction` + `list[MatchResult]` opcional |
| `explain_match` | Explicación biológica profunda de un par consulta–candidato | Zero-GPU (+ red opcional) | `query_signature` / `perturbation_id`, `candidate_id`, `context_id`, `include_literature: bool` | Genes concordantes, rutas Enrichr/g:Profiler, citas Europe PMC, metadatos Broad Hub, `ToxicityAlert` |
| `export_report` | Exportación de informe HTML autocontenido portable | Zero-GPU | Lista de `MatchResult` / sesión, `output_path`, título | Ruta del `.html` generado + resumen de provenance |

##### Recursos MCP (2 Resources)

| URI del Resource | Contenido expuesto |
| :--- | :--- |
| `phenocel://indices/catalog` | Inventario de índices disponibles (locales en caché y remotos en HF Datasets), versiones, contextos (`tahoe_solid`, `k562_aligned`), conteos de perturbaciones y estado de integridad. |
| `phenocel://contexts/{context_id}/metadata` | Metadatos técnicos del contexto celular: linaje base, suma UMI de normalización (`1543.0` / `12142.0`), tamaño del vocabulario HGNC, concentración estándar y estadísticas globales de calibración. |

#### 3.6.2 Composición con BioMCP y ToolUniverse

El servidor `phenocel-mcp` devuelve identificadores normalizados (símbolos **HGNC** en mayúsculas, nombres canónicos de fármacos, SMILES canónicos y PMIDs cuando procede) para encadenarse sin adaptadores adicionales con **BioMCP** o **ToolUniverse**:
- `phenocel-mcp` resuelve: *"¿qué compuestos revierten esta firma o imitan el knockdown de `MYC` en `k562_aligned` sin disparar alertas de citotoxicidad?"*
- `BioMCP` resuelve en el turno siguiente del agente: *"para los top-3 candidatos devueltos por PhenoCel, consulta ensayos clínicos activos, mutaciones asociadas y evidencia clínica profunda"*.

#### 3.6.3 Exportador HTML Autocontenido (`phenocel.reports`)

Genera un único archivo `.html` autocontenido (CSS/JS embebidos, sin dependencias CDN obligatorias para renderizar tablas y métricas) que incluye:
- Cabecera de **Provenance** completo (`model_id`, versión de índice, contexto, concentración, backend).
- Tabla de candidatos con puntuaciones duales (`Stage 1` + `Stage 2`), `tau_score`, `target_specificity_score` y badges visuales de `ToxicityAlert`.
- Desglose de genes concordantes/revertidos y rutas enriquecidas.
- **Enlaces profundos preconstruidos a STRING-db** (con la lista de genes clave del match codificada en parámetros URL para inspección inmediata de redes de interacción proteína-proteína en el navegador).

---

## 4. Topología del Repositorio

```text
phenocell/
├── pyproject.toml                  # Metadatos, entrypoints (phenocel, phenocel-mcp) y extras
├── README.md
├── LICENSE                         # Apache 2.0 (alineado con google/cellgemma-e4b)
├── docs/
│   ├── ARCHITECTURE.md             # Este documento (HOW)
│   ├── FUNCTIONAL_SPEC.md          # Personas, modos A/B/C, UX (WHAT/WHO)
│   ├── SCIENTIFIC_METHODOLOGY.md   # Fundamento bioinformatico y validacion (WHY)
│   └── DEVELOPMENT_PLAN.md         # Roadmap y compuertas por dia (WHEN)
├── src/
│   └── phenocel/
│       ├── __init__.py             # API publica minima (cero imports de torch)
│       ├── schemas.py              # Modelos Pydantic v2 (PerturbationSpec, MatchResult, ...)
│       ├── cli.py                  # Entrypoint CLI (search, reverse, target, simulate, serve-mcp, export-report)
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── prompt_builder.py   # Plantilla estricta Gemma 4 + kg_sentences + top-1000
│       │   ├── decoder_numpy.py    # NumPyExpressionDecoder (~25 lineas, safetensors.numpy)
│       │   ├── cache.py            # Cache SQLite determinista por SHA-256
│       │   └── backends/
│       │       ├── base.py         # Protocolo InferenceBackend + NullBackend
│       │       ├── remote_http.py  # RemoteHTTPBackend (httpx -> Modal)
│       │       └── local_hf.py     # LocalTransformersBackend (lazy import torch/transformers)
│       ├── index/
│       │   ├── __init__.py
│       │   ├── registry.py         # Descarga lazy desde HF Datasets + verificacion SHA-256
│       │   ├── store.py            # Carga de Parquet + CSR + float16 + null_distributions
│       │   └── alignment.py        # Utilidades de renormalizacion 12142.0 -> 1543.0 UMI
│       ├── scoring/
│       │   ├── __init__.py
│       │   ├── dual_space.py       # XSum, XCos (Stage 1 CSR) + Z-score/Spearman (Stage 2)
│       │   ├── calibration.py      # Calibracion tau empirica (searchsorted) + promiscuidad
│       │   └── guardrails.py       # viability_stress_score + target_specificity_score
│       ├── enrichment/
│       │   ├── __init__.py
│       │   ├── client.py           # httpx.AsyncClient para Enrichr/g:Profiler + Europe PMC
│       │   └── cache.py            # Cache SQLite TTL 30d
│       ├── reports/
│       │   ├── __init__.py
│       │   └── html_export.py      # Generador HTML autocontenido + enlaces STRING-db
│       └── mcp/
│           ├── __init__.py
│           └── server.py           # FastMCP (6 tools + 2 resources; stdio / streamable-http)
├── scripts/
│   ├── smoke_test_modal.py         # Dia 1: validacion de serving Gemma4ForCausalLM y latencia
│   ├── curate_catalogs.py          # Dia 2: RDKit SMILES (Broad Hub) + interseccion kg_sentences
│   ├── benchmark_quantization.py   # Dia 3: bf16 vs int8/nf4 (PDS, DES, Jaccard/RBO)
│   ├── build_index_modal.py        # Pipeline offline distribuido en Modal -> HF Datasets
│   ├── build_null_distributions.py # Matriz nula empirica all-vs-all (Q=301) + Szalai
│   └── serve_modal_endpoint.py     # Despliegue opcional del endpoint HTTP serverless
├── app/
│   └── streamlit_app.py            # Demo interactivo opcional (extra [ui], desacoplado del core)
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
   - Expone un endpoint HTTPS autenticado por *bearer token* para `RemoteHTTPBackend`.
   - Utiliza `@modal.enter()` para cargar los pesos desde el Modal Volume al arrancar el contenedor, con ventana de enfriamiento (`scaledown_window`) ajustable para equilibrar latencia y coste cero en reposo.

---

## 6. Decisiones Técnicas Abiertas (Compuertas Empíricas)

Los siguientes parámetros arquitectónicos y de despliegue se mantienen **explícitamente abiertos** por diseño. No se fijan de forma especulativa; cada uno se bloquea mediante evidencia empírica en las compuertas del plan de ejecución (ver [`DEVELOPMENT_PLAN.md`](./DEVELOPMENT_PLAN.md) y protocolos de medición en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)):

| # | Decisión abierta | Opciones candidatas | Compuerta empírica y criterio de cierre |
| :-: | :--- | :--- | :--- |
| **1** | **Motor de serving en Modal** | `vLLM` vs `SGLang` vs `transformers` *batched* | **Día 1 (Smoke Test):** verificar compatibilidad real de ruedas actuales con `Gemma4ForCausalLM` (`hidden_size_per_layer_input=256`, `vocab_size=282240`, `num_kv_shared_layers=18`, `transformers 5.x`) sin degradación numérica ni errores de atención híbrida, midiendo *throughput* tokens/s. |
| **2** | **Capping de `max_new_tokens` y `n_repeats`** | `max_new_tokens` `< 8192` (p.ej. 1024–4096) y `n_repeats` (3 vs 5 vs 10) | **Día 1:** medir distribución empírica de longitudes generadas (`+GENE`/`-GENE`) y varianza intra-perturbación a `temperature=0.7` para fijar el equilibrio coste/estabilidad sin truncar señal útil. |
| **3** | **Concentración estándar y estrategia de `k562_aligned`** | `0.5 uM` vs `1.0 uM`; `k562` renormalizado + `tahoe` vs `sciplex` | **Día 1–2 (Piloto 15 compuestos):** evaluar recuperación de controles positivos biológicos en K562 (p.ej. Imatinib, Vorinostat, Everolimus) evitando toxicidad inespecífica de dosis altas (`10 uM`). |
| **4** | **Recuento exacto de perturbaciones v0.1** | Tamaño final del catálogo de fármacos y genes CRISPR | **Día 2:** determinado tras canonicalización SMILES con RDKit del Broad Repurposing Hub (`Launched + Phase 3` y subconjunto curado) e intersección exacta de COSMIC/OpenTargets con las claves de `kg_sentences.json`. |
| **5** | **Configuración segura de cuantización local** | `bf16` vs `8-bit` vs `4-bit NF4` (siempre manteniendo tablas de embeddings génicos en `bf16`) | **Día 3 (Benchmark de Cuantización):** decidir qué modos pueden recomendarse en `LocalTransformersBackend` evaluando **PDS**, **DES / delta-Pearson en LFC** y **Stage 1 Top-50 Jaccard/RBO** (nunca Pearson global de expresión). |
| **6** | **Nombre definitivo en PyPI y plantilla HTML/UI** | `phenocel` vs `phenocell`; motor de plantilla HTML autocontenido | **Pre-publicación:** confirmar disponibilidad en PyPI antes de fijar `[project].name` en `pyproject.toml` y cerrar la librería mínima de renderizado HTML/Streamlit. |
