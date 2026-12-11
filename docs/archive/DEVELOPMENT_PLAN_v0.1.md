# PhenoCel — Plan de Desarrollo, Puertas Empíricas y Roadmap

> **Ámbito de este documento:** Este documento define el **CUÁNDO**, el **ORDEN DE EJECUCIÓN**, las **PUERTAS DE DECISIÓN EMPÍRICA (Decision Gates)**, el **PRESUPUESTO Y GESTIÓN DE RIESGOS** y el **ROADMAP POST-v0.1** de **PhenoCel** (licencia Apache 2.0).
>
> **Referencias cruzadas (regla de cero solapamiento):**
> - Requisitos de producto, casos de uso, herramientas MCP y flujos de usuario → [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md)
> - Topología de módulos, esquemas de artefactos, contratos de datos y diagramas de sistema → [`ARCHITECTURE.md`](./ARCHITECTURE.md)
> - Fundamento bioinformático, métricas (`XSum`, `XCos`, $\tau$-score, `PDS`, `DES`) y diseño de benchmarks → [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)

---

## 1. Filosofía de Ejecución: "Empirical-First, Zero Over-Specification"

El desarrollo de herramientas basadas en modelos fundacionales recientes (`google/cellgemma-e4b` sobre `Gemma4ForCausalLM`, `transformers 5.x`) suele fracasar por dos extremos opuestos: improvisar sin contratos base o sobre-especificar hiperparámetros y motores de inferencia antes de medirlos sobre GPU real.

PhenoCel adopta una disciplina **Empirical-First**: bloqueamos hoy aquello que ya fue verificado directamente sobre los artefactos de `google/cellgemma-e4b` y la literatura de conectividad transcripcional, y dejamos **explícitamente abiertas 6 decisiones operativas** que se cierran con micro-experimentos rápidos y baratos antes de comprometer cómputo masivo o empaquetado final.

### 1.1 Qué está CERRADO hoy (invariantes de v0.1)

| Dimensión | Decisión cerrada | Motivo / Evidencia verificada |
| :--- | :--- | :--- |
| **Contrato de prompt CellGemma** | Plantilla no conversacional exacta (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`, `add_special_tokens=False`, sin system/chat/thinking; `kg_sentences.json` obligatorio en CRISPR/citoquinas). | Verificado directamente sobre el repositorio oficial `google/cellgemma-e4b`. Cualquier desvío degrada la generación de tokens `+GENE`/`-GENE`. |
| **Arquitectura Zero-GPU First** | Índices precomputados en artefactos locales compactos (~80–150 MB en RAM), distribuidos vía Hugging Face Datasets; sin Docker ni bases vectoriales externas. | Permite instalación en <1 minuto en cualquier portátil y búsqueda en <10 ms en NumPy puro. |
| **Stage 2 en NumPy puro** | Ejecución del `ExpressionDecoder` (`12.1 KB` en `model.safetensors`) usando `safetensors.numpy` + `numpy`, sin dependencia de PyTorch en el paquete core. | Elimina ~2 GB de dependencia innecesaria en los modos Zero-GPU y Remote HTTP. |
| **Alineamiento de linaje** | Dos contextos complementarios en v0.1: `tahoe_solid` (tumor sólido nativo) y `k562_aligned` (CRISPRi en K562 + fármacos evaluados sobre las mismas células control de K562 renormalizadas de `12142.0` a `1543.0` UMIs en los 18.127 genes compartidos). | Verificado sobre `controls_sample.json`: las escalas UMI difieren ~8× y genes clave (`EGFR`, `HBG2`, `BCR/ABL1`) son incompatibles entre linajes. |
| **Espacio dual + $\tau$ empírico real** | Matching primario en Stage 1 (invariante al ensayo) + secundario en Stage 2 (LFC continuo), calibrado con $\tau$-score sobre la matriz real `drug × drug` (no ruido sintético), más `viability_stress_score` y `target_specificity_score`. | Mitiga confusores de citotoxicidad, promiscuidad transcripcional y diferencias de escala entre ensayos (ver [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)). |
| **Infraestructura batch** | **Modal** (Python GPU serverless: L40S / A100, auto-escala a 0 € en reposo). | Evita costes fijos de instancias dedicadas y permite paralelización por lotes con *volumes* persistentes. |
| **Ecosistema MCP composable** | `phenocel-mcp` (FastMCP) centrado en perturbación, búsqueda inversa y explicación; enriquecimiento ligero sin API keys (`Enrichr/g:Profiler` + `Europe PMC`) diseñado para componerse con **BioMCP** y **Biomni/ToolUniverse**. | Evita reinventar gateways clínicos/literarios completos y maximiza interoperabilidad agéntica. |

### 1.2 Qué se deja ABIERTO a propósito hasta medirlo

No fijamos en papel —sino mediante las **6 Puertas de Decisión Empírica** de la Sección 2— el motor de serving exacto en Modal, el modelo/dosis óptimo para `k562_aligned`, el recorte de `max_new_tokens` y número de réplicas (`n_repeats`), el recuento exacto de compuestos/genes tras filtrado bioinformático, el nivel mínimo de cuantización aceptable para inferencia local y el nombre definitivo del paquete en PyPI.

---

## 2. Puertas de Decisión Empírica (Decision Gates)

Ninguna fase consume cómputo masivo ni bloquea un compromiso público sin antes cerrar su puerta correspondiente. El resultado de cada puerta se registra en el historial del repositorio (p. ej., `docs/DECISIONS.md` o bitácora de experimentos) junto a los números medidos.

### 2.1 Resumen Ejecutivo de Gates

| Gate | Cuándo | Pregunta abierta | Micro-experimento decisor | Coste / Tiempo estimado |
| :--- | :--- | :--- | :--- | :--- |
| **Gate 1** | **Día 1** | ¿`vLLM`, `SGLang` o `transformers` batched en Modal? | Smoke test con 10 prompts reales en L40S/A100 comparando validez de tokens `+GENE`/`-GENE` y *throughput* (tokens/s). | ~15 min / <\$1 |
| **Gate 2** | **Día 1** | ¿`tahoe` renormalizado vs `sciplex` en `k562_aligned` y concentración `0.5 uM` vs `1.0 uM`? | Piloto de 15 fármacos en K562 con 3 controles positivos (`Imatinib`, `Vorinostat`, `Everolimus`) + 12 distractores. | ~25 min / ~\$1–2 |
| **Gate 3** | **Día 1** | ¿Qué `max_new_tokens` y `n_repeats` (3 vs 5) usar en el batch? | Medición de percentiles P50/P95/P99 de longitud generada y estabilidad Top-50 (RBO/Jaccard) en el piloto del Día 1. | 0 extra (mismo piloto) |
| **Gate 4** | **Día 2** | ¿Conteo final de catálogo de fármacos y genes CRISPR? | Script de limpieza RDKit sobre Broad Hub (`Launched + Phase 3`) e intersección COSMIC/OpenTargets ∩ `kg_sentences.json`. | ~10 min CPU / \$0 |
| **Gate 5** | **Día 3** | ¿Es viable recomendar `4-bit NF4` en local o solo `8-bit` (embeddings en `bf16`)? | Benchmark de cuantización sobre subconjunto representativo midiendo `PDS`, `DES`/delta-Pearson y solapamiento Top-50 vs `bf16`. | ~30 min / ~\$1–2 |
| **Gate 6** | **Día 5** | ¿`phenocel` vs `phenocell` en PyPI y disponibilidad en HF Datasets? | Verificación real contra PyPI / TestPyPI, HF Datasets y comprobación de wheel limpia sin PyTorch. | ~15 min / \$0 |

---

### 2.2 Especificación y Criterios de Decisión por Gate

#### Gate 1 (Día 1): Motor de Serving en Modal para `Gemma4ForCausalLM`
- **Contexto técnico:** `google/cellgemma-e4b` usa `model_type: "gemma4_text"` (`transformers 5.18.0.dev0`), Per-Layer Embeddings (`hidden_size_per_layer_input=256`) y `vocab_size=282240`. Es posible que las *wheels* vigentes de `vLLM` no soporten PLE de Gemma 4 o presenten degradación silenciosa en tokens de genes.
- **Experimento:** Ejecutar `scripts/smoke_test_modal.py` sobre 10 prompts idénticos (5 `tahoe`, 5 `k562`) con semilla fija en: (a) `vLLM`, (b) `SGLang`, (c) `transformers` en `bfloat16` con batching estático/dinámico (`sdpa` / `torch.compile`).
- **Criterio de decisión:**
  1. **Filtro duro de fidelidad:** >99% de tokens generados deben pertenecer al formato válido `+GENE`/`-GENE` y reproducir distribución de longitud y signos coherente con `transformers` de referencia (sin colapso a `<eos>` ni basura léxica).
  2. **Selección por throughput:** Entre los motores que pasen el filtro duro, elegir el de mayor *throughput* efectivo (perturbaciones/minuto en L40S/A100). Si ni `vLLM` ni `SGLang` soportan PLE limpiamente en Día 1, se fija **`transformers` batched** con paralelismo horizontal en Modal (varios contenedores simultáneos).

#### Gate 2 (Día 1): Contexto `k562_aligned` (`tahoe` renormalizado vs `sciplex`) y Concentración (`0.5 uM` vs `1.0 uM`)
- **Contexto técnico:** `tahoe` exhibe un Pearson $\Delta$ de `0.73±0.01` en *Unseen Cell Line* frente a `0.23–0.28` de `sciplex`, pero requiere renormalizar las células control de K562 (`12142.0 -> 1543.0` UMIs en `log1p`, 18.127 genes compartidos). Además, debemos elegir una concentración moderada única para v0.1 que capture señal sin disparar citotoxicidad pan-tóxica (`10 uM`).
- **Experimento:** Piloto de **15 fármacos** en K562: 3 controles positivos anclados a dianas expresadas en K562 (**`Imatinib`** ↔ `ABL1`/`BCR`, **`Vorinostat`** ↔ `HDAC1`, **`Everolimus`** ↔ `MTOR`) + 12 compuestos de mecanismos distintos como distractores, evaluados en 4 combinaciones (`tahoe_renorm` vs `sciplex`) × (`0.5 uM` vs `1.0 uM`) frente a los perfiles CRISPRi de `ABL1`, `HDAC1` y `MTOR` en `k562`.
- **Criterio de decisión:**
  - Elegir la combinación (decoder + concentración) que maximice el **rango de recuperación (Top-3 / MRR)** de los 3 pares positivos sin elevar de forma anómala el `viability_stress_score` en los 12 distractores.
  - Si `0.5 uM` y `1.0 uM` empatan en recuperación de controles positivos, priorizar **`0.5 uM`** (coincide con el ejemplo oficial de la model card y minimiza estrés inespecífico).

#### Gate 3 (Día 1): Tope de `max_new_tokens` y Número de Réplicas (`n_repeats`)
- **Contexto técnico:** La model card oficial configura `max_new_tokens=8192` con `temperature=0.7`. Generar hasta 8192 tokens innecesariamente o usar demasiadas réplicas multiplica el coste del batch de ~2.000 fármacos.
- **Experimento:** Con los resultados del piloto del Día 1, medir:
  1. Distribución de longitud real hasta `<turn|>` (P50, P95, P99 y máximo).
  2. Estabilidad del vector agregado de Stage 1 (RBO / Jaccard en Top-50 y Top-150) al promediar `n = 1, 3, 5` réplicas sobre células control distintas frente a una referencia de `n = 10` réplicas.
- **Criterio de decisión:**
  - Fijar `max_new_tokens = ceil(P99 * 1.25)` redondeado a múltiplo de 256 (nunca truncando más del 1% de secuencias).
  - Elegir `n_repeats = 3` si alcanza ≥0.85 de correlación/estabilidad frente a `n = 10` y mantiene el presupuesto de Fase 2 holgadamente dentro del crédito Starter; en caso contrario subir a `n_repeats = 5`.

#### Gate 4 (Día 2): Tamaño Exacto del Catálogo Curado (Fármacos y Genes CRISPR)
- **Contexto técnico:** El Broad Drug Repurposing Hub contiene entradas duplicadas, sales, mezclas y SMILES malformados; por otro lado, todo gen CRISPR requiere entrada verificada en `kg_sentences.json` (30,8 MB).
- **Experimento:** Ejecutar el pipeline determinista de curación con **RDKit** sobre Broad Drug Repurposing Hub filtrado a fase clínica `Launched + Phase 3` (desalado, canonicalización SMILES, filtro de peso molecular / orgánicos estándar, deduplicación por InChIKey) e intersecar una lista curada de ~300–500 dianas oncológicas/terapéuticas (**COSMIC Cancer Gene Census + OpenTargets**) con `kg_sentences.json` y los genes expresados en `k562`.
- **Criterio de decisión:**
  - Bloquear los ficheros deterministas `catalog_drugs_v0.1.parquet` (rango esperado ~1.500–2.500 compuestos únicos) y `catalog_crispr_v0.1.parquet` (rango esperado ~300–500 genes) antes de lanzar el batch en Modal.
  - Exigir que el 100% de los controles positivos y clases de MoA principales (≥5 compuestos por MoA para el benchmark de Self-Retrieval) sobrevivan al filtrado.

#### Gate 5 (Día 3): Viabilidad de Cuantización Local (`bf16` vs `8-bit` vs `4-bit NF4`)
- **Contexto técnico:** `google/cellgemma-e4b` ocupa ~15.46 GB en `bfloat16`, lo que supera GPUs de consumo de 8–12 GB. Sin embargo, cuantizar indiscriminadamente el vocabulario de 282.240 tokens puede destruir el orden fino de los ~19.881 genes de Stage 1.
- **Experimento:** Evaluar 50 perturbaciones diversas en tres configuraciones: (a) `bf16` (referencia), (b) `8-bit` (embeddings/cabeza de vocabulario en `bf16`), (c) `4-bit NF4` (embeddings/cabeza de vocabulario en `bf16`). Medir **`PDS`**, **`DES` / delta-Pearson sobre LFC** y **Top-50 Jaccard/RBO** frente a `bf16` (evitando Pearson global de expresión absoluta).
- **Criterio de decisión:**
  - **Recomendar `4-bit NF4` en modo local (`--device cuda`)** solo si conserva ≥90% del `PDS` de `bf16` y Top-50 RBO ≥0.75.
  - Si `4-bit` degrada por debajo del umbral pero `8-bit` lo supera, documentar y soportar únicamente **`8-bit` como mínimo local** (16 GB VRAM) y dirigir a usuarios con <16 GB VRAM a **Zero-GPU + Modal remoto**.
  - Si ambos degradan severamente, mantener `bf16` estricto para inferencia on-demand.

#### Gate 6 (Día 5 / Pre-PyPI): Empaquetado Público y Disponibilidad de Nombres
- **Contexto técnico:** El repositorio usa internamente `phenocel` en CLI y módulo Python, pero la disponibilidad en PyPI y Hugging Face Datasets debe verificarse antes de publicar metadatos, README y guías de instalación.
- **Experimento:** Consultar disponibilidad real de `phenocel` vs `phenocell` en PyPI y en el namespace de Hugging Face Datasets; probar instalación limpia desde TestPyPI en un entorno virtual vacío (`uv venv` + `uv pip install`) sin GPU ni PyTorch.
- **Criterio de decisión:**
  - Confirmar el nombre oficial de distribución (`phenocel` preferido; `phenocell` como alternativa si existe colisión) y congelar `pyproject.toml`, `README.md` y el comando `uvx` antes de publicar `v0.1.0`.

---

## 3. Mapa de Sesiones Atómicas (S1A–S5B) y Plan por Fases

Para evitar pérdida de contexto, mezcla de logs de GPU con código determinista y deriva respecto a los invariantes, las 5 fases del proyecto se ejecutan en **11 sesiones atómicas** (`S1A`–`S5B`, incluyendo la validación externa CPU `S3C` y el desdoblamiento de Fase 5 en Web App dedicada `S5A` y Release `S5B`; una conversación limpia por sesión, 30–90 min cada una). Regla central: **separar siempre las sesiones de código determinista en CPU local de las sesiones de ejecución empírica/GPU en Modal**.

### 3.1 Mapa de Sesiones y Enrutamiento de Agentes

| Fase | Sesión | Objetivo único | Entorno | Agentes (`.agents/plugins/phenocel-team/`) | Handoff / Cierre |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **F1** | **S1A** | Cimientos Zero-GPU (`pyproject.toml`, `schemas.py` base, `prompt_builder.py`, `decoder_numpy.py`, tests de contrato y paridad `<1e-5`) | CPU local | `phenocel-mcp-platform` + `phenocel-inference-gpu` → `phenocel-scientific-reviewer` | Tests unitarios en verde sin `torch` en core |
| **F1** | **S1B** | Volumen Modal + `scripts/smoke_test_modal.py` (serving Gemma 4, piloto 15 fármacos K562 + dosis, `max_new_tokens` y `n_repeats`) | Modal GPU | `phenocel-inference-gpu` + `phenocel-bio-math` | **Gates 1, 2 y 3 cerrados** en `SESSION_LOG.md` |
| **F2** | **S2A** | `index/alignment.py` (`12142→1543` UMIs) + `scripts/curate_catalogs.py` (Broad Hub RDKit + COSMIC/OpenTargets ∩ `kg_sentences.json`) | CPU local | `phenocel-bio-math` → `phenocel-scientific-reviewer` | **Gate 4 cerrado** (`catalog_*.parquet` congelados) |
| **F2** | **S2B** | Batch distribuido en Modal (`build_index_modal.py`, checkpointing cada 100), matriz nula real `drug × drug` y subida a HF Datasets | Modal GPU | `phenocel-inference-gpu` + `phenocel-bio-math` | Índices `tahoe_solid` + `k562_aligned` en HF (`<150 MB`, 0 `NaN`) |
| **F3** | **S3A** | `index/registry.py`, `store.py`, `scoring/` (`XSum`, `XCos`, $\tau$, Szalai, especificidad) y `enrichment/` (Enrichr + Europe PMC + SQLite) | CPU local | `phenocel-bio-math` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | Scoring `<10 ms` + suite unitaria en verde |
| **F3** | **S3B** | `scripts/run_benchmarks.py` (MoA Self-Retrieval + controles positivos) y `scripts/benchmark_quantization.py` (`PDS`/`DES`/Top-50 RBO) | CPU + Modal GPU | `phenocel-bio-math` + `phenocel-inference-gpu` → `phenocel-scientific-reviewer` | **Gate 5 cerrado** + `benchmarks/results_v0.1.json` congelado |
| **F3** | **S3C** | `scripts/run_s3c_external_benchmarks.py` (estratificación biológica a-priori de B1, cara a cara Modo A vs `SigCom LINCS` y nuevo Benchmark 4 Modo B sobre 7 cohortes humanas `CREEDS/GEO` + `Open Targets 26.09`) | CPU local (`$0` GPU) | `phenocel-bio-math` → `phenocel-scientific-reviewer` | `benchmarks/results_v0.1.json` re-consolidado con B1 estratificado, B2 externo y Benchmark 4 Modo B |
| **F4** | **S4A** | Servidor `FastMCP` (6 tools + 2 resources), CLI `Typer` (6 subcomandos), `remote_http.py`, `local_hf.py` y tests de integración | CPU local | `phenocel-mcp-platform` + `phenocel-inference-gpu` | Suite integración MCP + CLI 100% en verde |
| **F4** | **S4B** | `reports/html_export.py` (HTML autocontenido + badges + STRING-db) + prueba E2E real en cliente MCP + receta **BioMCP** | CPU local | `phenocel-viz-docs` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | Reporte HTML offline + receta BioMCP validada |
| **F5** | **S5A** | **`PhenoCel Spatial Atlas` (`app/`):** precomputo CPU de embeddings 3D (`scripts/build_spatial_embeddings.py`), API fina `FastAPI` sobre `PhenoCelService`, frontend `React/TS/Tailwind + motion + @react-three/fiber + SmilesDrawer/3Dmol` (*Gallery Stone / Obsidian*, *Progressive Disclosure* en 3 capas, 60 fps), tests de API/build y `Dockerfile` multi-stage validado en local | CPU local (`$0` GPU) | `phenocel-viz-docs` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | Web app Zero-GPU + `Dockerfile` verificados contra `.cache/indices/v0.1/` |
| **F5** | **S5B** | Publicación HF Datasets (`--stage publish`), deploy del Docker Space en HF CPU gratuita, `README.md` con tablas verbatim de `results_v0.1.json` + capturas/GIF (web app y MCP), auditoría `scientific-release-gate` y release PyPI `v0.1.0` | CPU local (`$0` GPU) | `phenocel-viz-docs` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | **Gate 6 cerrado** + HF Datasets + HF Space + release `v0.1.0` publicada |

> **Protocolo de relevo entre sesiones:** Cada sesión comienza leyendo `AGENTS.md`, `docs/SESSION_LOG.md` y su bloque de fase en este documento, y **termina actualizando `docs/SESSION_LOG.md`** con los archivos tocados, comandos verificados y cualquier Gate cerrado con sus números medidos.

### 3.2 Detalle y Definition of Done (DoD) por Fase

Cada fase culmina con una **Definition of Done (DoD)** objetiva y verificable mediante comandos automatizados o artefactos observables.

### Fase 1 (Día 1): Scaffold, Contratos de CellGemma, Stage 2 NumPy y Smoke Test Modal
**Objetivo:** Establecer los cimientos sin deuda técnica, garantizar fidelidad matemática 1:1 con `google/cellgemma-e4b` y cerrar los **Gates 1, 2 y 3**.

- **Entregables principales:**
  1. Estructura de proyecto con `uv` y `pyproject.toml` (núcleo ligero Zero-GPU sin PyTorch; extras opcionales `[mcp]`, `[inference-local]`, `[batch]`, `[ui]`, `[dev]`).
  2. `src/phenocel/inference/prompt_builder.py`: constructor estricto de prompts (pequeña molécula, CRISPR con `kg_sentences.json`, citoquina y bloques combinatorios; verificación de `<turn|>` y `add_special_tokens=False`).
  3. `src/phenocel/inference/decoder_numpy.py`: implementación en **NumPy puro** de Stage 2 cargando `model.safetensors` (12.1 KB) vía `safetensors.numpy` (`BatchNorm1d`, 3 capas `Linear+ReLU`, `Linear(32,1)` y soft-clamp exponencial `baseline + delta >= 0`).
  4. Suite de tests unitarios:
     - `tests/unit/test_prompt_contract.py` (valida preámbulo verbatim, delimitadores de turno, ausencia de tokens de chat/thinking y resolución de `kg_sentences.json`).
     - `tests/unit/test_decoder_parity.py` (verifica paridad numérica exacta `atol=1e-5` entre el decoder NumPy puro y la fórmula PyTorch oficial de Google sobre los decoders `tahoe` y `k562`).
  5. `scripts/smoke_test_modal.py`: ejecuta las pruebas de **Gate 1** (serving), **Gate 2** (piloto de 15 fármacos en `k562_aligned`) y **Gate 3** (longitud de tokens y varianza entre réplicas).

- **Definition of Done (DoD — Fase 1):**
  - [x] `uv run pytest tests/unit/test_prompt_contract.py tests/unit/test_decoder_parity.py` pasa al 100% en CPU sin PyTorch instalado en el entorno base (el test de paridad puede usar el entorno `[dev]`/`[inference-local]` con PyTorch solo como oráculo de referencia).
  - [x] `scripts/smoke_test_modal.py` completado en Modal con logs guardados.
  - [x] **Gates 1, 2 y 3 cerrados por escrito**: motor de serving seleccionado, configuración de `k562_aligned` y concentración (`0.5 uM` vs `1.0 uM`) confirmadas, y valores de `max_new_tokens` y `n_repeats` fijados para Fase 2.

---

### Fase 2 (Día 2): Curación de Catálogos, Pipeline Batch en Modal e Índices en HF Datasets
**Objetivo:** Generar los índices duales completos de v0.1, calcular las distribuciones empíricas reales para $\tau$-score y publicar los artefactos listos para consumo Zero-GPU. Cierra el **Gate 4**.

- **Entregables principales:**
  1. `scripts/curate_catalogs.py`: limpieza determinista con RDKit de Broad Drug Repurposing Hub (`Launched + Phase 3`) e intersección de ~300–500 genes COSMIC/OpenTargets con `kg_sentences.json` y genes expresados en `k562` (**cierra Gate 4**). Reporte limpio de compuestos/genes descartados en `skipped_entries.jsonl`.
  2. `scripts/build_index_modal.py`: pipeline batch serverless en Modal con:
     - Lectura de pesos de `google/cellgemma-e4b` cacheados en Modal Volume (evita re-descargar 15.46 GB por contenedor).
     - Ejecución paralela distribuida sobre bloques de perturbaciones.
     - *Checkpointing* incremental cada 100 perturbaciones en Modal Volume (`resume=True` ante interrupciones).
     - Cálculo inmediato de Stage 1 (matriz dispersa CSR de rangos/pesos) y Stage 2 (`float16` LFC) para:
       - Índice **`tahoe_solid`** (fármacos sobre células control nativas `tahoe`).
       - Índice **`k562_aligned`** (fármacos sobre células control K562 renormalizadas según Gate 2 + **`k562_crispr`** sobre células control nativas K562).
  3. `scripts/build_null_distributions.py`: cómputo de la matriz empírica real `drug × drug` (`null_distributions.npz`) para calibración de $\tau$-score y cálculo precomputado de `promiscuity_score` y `viability_stress_score` base.
  4. Publicación de los artefactos versionados (`v0.1`: `metadata.parquet`, `stage1_ranks.npz`, `stage2_lfc.npy`, `null_distributions.npz` y manifiesto con SHA-256) en **Hugging Face Datasets**.

- **Definition of Done (DoD — Fase 2):**
  - [x] **Gate 4 cerrado** con conteos exactos de compuestos y genes documentados y 100% de controles positivos presentes.
  - [x] Índices `tahoe_solid` y `k562_aligned` generados al 100% sin fallos silenciosos (tasa de error de inferencia <1% y cada fallo auditado en log).
  - [x] Verificación de integridad: carga completa en memoria local (CPU) en <2 segundos, huella RAM ≤150 MB por índice y ausencia de `NaN`/`Inf` en `stage1_ranks.npz`, `stage2_lfc.npy` y `null_distributions.npz`.
  - [x] Artefactos accesibles públicamente en Hugging Face Datasets ([`blaasshhh/phenocel-indices`](https://huggingface.co/datasets/blaasshhh/phenocel-indices), tag `v0.1`, Apache-2.0) con anclas SHA-256 `10/10` verificadas tras descarga limpia.

---

### Fase 3 (Día 3): Motor de Scoring, Enriquecimiento Fino y Suite de Validación Científica
**Objetivo:** Implementar la matemática de conectividad calibrada y los guardrails biológicos, conectar enriquecimiento ligero sin API keys y ejecutar la batería completa de benchmarks de 2026. Cierra el **Gate 5**.

- **Entregables principales:**
  1. `src/phenocel/scoring/`: implementación pura en NumPy/SciPy del espacio dual (Stage 1 `XSum`/`XCos` + Stage 2 `XSum`/`XCos`/Spearman $\rho$), calibración $\tau$-score empírica `[-100, +100]`, `viability_stress_score`, `target_specificity_score` y `promiscuity_score` (detalles formales en [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)).
  2. `src/phenocel/enrichment/`: conectores finos, cacheados y sin API key para **Enrichr / g:Profiler** (vías biológicas sobre Top DEGs) y **Europe PMC** (evidencia bibliográfica rápida), complementados con metadatos locales de Broad Hub.
  3. `scripts/run_benchmarks.py`: ejecuta y exporta a JSON/Markdown las 3 validaciones científicas clave:
     - **Benchmark 1 — MoA Self-Retrieval:** AUROC y Recall@10 sobre Broad Hub (`Launched + Phase 3`) comparando Stage 1 `XSum`/`XCos` calibrado vs baseline de coseno en transcriptoma completo.
     - **Benchmark 2 — Controles Biológicos Positivos Alineados por Linaje:** recuperación CRISPR ↔ fármaco en `k562_aligned` (`ABL1/BCR`↔`Imatinib`, `HDAC1`↔`Vorinostat`, `MTOR`↔`Everolimus`, etc.) + validación smoke de modulación en tumor sólido (`GPNMB`/`EGFR` en `tahoe_solid`).
     - **Benchmark 3 — Cuantización Local (`Gate 5`):** comparación `bf16` vs `8-bit` vs `4-bit NF4` (embeddings en `bf16`) mediante `PDS`, `DES`/delta-Pearson y Top-50 Jaccard/RBO.
  4. `scripts/run_s3c_external_benchmarks.py` *(Mini-Sesión S3C, 100% CPU / `$0` GPU)*: extiende la validación de Fase 3 con:
     - **Estratificación biológica a-priori de Benchmark 1:** expresión basal de diana (`controls_sample.json`, `>= 0.10`), actividad transcripcional intrínseca (`stage2_l2_norm` Q1..Q4, análogo `TAS`) y familias terapéuticas intracelulares vs neuro/cardiovasculares vs anti-infecciosas.
     - **Comparativa externa Modo A vs `SigCom LINCS` (`L1000 Consensus 2021`):** evaluación simétrica en universo compartido 1:1 (`K = 1,870` fármacos) y catálogo nativo (`2,763` vs `33,608`), con latencia operativa CPU offline vs HTTP.
     - **Benchmark 4 — Validación Cuantitativa de Modo B (`CREEDS / GEO` + `Open Targets 26.09`):** reversión de 7 cohortes humanas reales de cáncer (`5` tumores sólidos en `tahoe_solid` + `2` leucemias mieloides en `k562_aligned`) comparando PhenoCel (sin filtro y con guardrails Szalai), coseno ingenuo invertido y `SigCom LINCS`, más auditoría diferencial de confusión por citotoxicidad en Top-25.

- **Definition of Done (DoD — Fase 3):**
  - [x] Latencia de consulta inversa (Modos A, B y C) medida en CPU local <50 ms (objetivo <10 ms en scoring NumPy puro).
  - [x] Tests unitarios de scoring (simetría/signo de reversión, rango acotado `[-100, +100]` de $\tau$, detección determinista de confusor citotóxico y degradación elegante si Enrichr/Europe PMC están offline) en verde.
  - [x] `scripts/run_benchmarks.py` y `scripts/run_s3c_external_benchmarks.py` ejecutados por completo con tablas reproducibles offline guardadas en `benchmarks/results_v0.1.json` y `benchmarks/s3c_mode_b_cohorts_v0.1.json`.
  - [x] **Gate 5 cerrado** con decisión documentada sobre política de cuantización local.

---

### Fase 4 (Día 4): Servidor MCP (`FastMCP`), CLI (`Typer`), Reporte HTML y Pruebas E2E
**Objetivo:** Exponer todo el motor a través de interfaces limpias para agentes (MCP) y humanos (CLI + HTML), validando la experiencia real extremo a extremo y la composición con **BioMCP**.

- **Entregables principales:**
  1. `src/phenocel/mcp/server.py`: servidor `FastMCP` (`phenocel-mcp`) con soporte `stdio` y `streamable-http`, exponiendo las **6 tools y 2 resources** especificadas en [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md) y [`ARCHITECTURE.md`](./ARCHITECTURE.md).
  2. `src/phenocel/cli.py`: interfaz `Typer` (`phenocel`) para gestión de caché/índices (`index pull/status`), consultas Modos A/B/C, explicación de coincidencias, diagnóstico del entorno y lanzamiento del servidor MCP.
  3. `src/phenocel/reports/html_export.py`: generador de reporte HTML autocontenido (un único archivo sin servidor) con tabla interactiva de candidatos, badges de $\tau$-score / alerta de viabilidad / especificidad, gráfico de genes impulsores y enlaces directos (o subgrafo embebido) a **STRING-db**.
  4. Guía y prueba práctica de **composición multi-MCP** (`phenocel-mcp` + **BioMCP**): flujo verificado donde `phenocel-mcp` propone candidatos de reversión/fenocopia y **BioMCP** consulta ensayos clínicos (ClinicalTrials.gov) y variantes/literatura biomédica en la misma sesión agéntica.

- **Definition of Done (DoD — Fase 4):**
  - [x] Suite de tests de integración del servidor MCP (invocación de las 6 tools y 2 resources vía cliente MCP de pruebas) pasando al 100% *(implementado con 6 tools + 4 recursos estáticos + 1 resource template; verificado en `tests/integration/test_mcp_server.py`, `test_mcp_transports.py` y `test_cli.py`, incluyendo exportación HTML real y rama defensiva `NotImplementedError`)*.
  - [x] Prueba E2E completada en dos superficies cliente MCP reales (`stdio` subproceso real y `streamable-http` servidor TCP real en `127.0.0.1:<puerto_efímero>/mcp`, más `phenocel export-report` CLI) sobre `.cache/indices/v0.1` ejecutando casos reales de cada modo (A: `MTOR`/`ABL1`, B: cohortes humanas `CREEDS` AML `GSE9476` y Melanoma `GSE3189`, C: `GPNMB` `up`/`down` [soft-clamp] y `EGFR` `down`) y exportando `8/8` reportes HTML autocontenidos válidos con paridad exacta `stdio ↔ streamable-http` (`benchmarks/s4b_mcp_biomcp_e2e.json`; *snippet `mcpServers` listo en `phenocel://docs/biomcp-recipes` para inspección GUI interactiva en Claude Desktop / Cursor / T3 Code*).
  - [x] Receta composable `phenocel-mcp` + `BioMCP` (`uvx --from biomcp-python==0.7.3 biomcp run`, `36` tools) probada en vivo en una misma sesión multi-MCP (`6/6` pasos BioMCP `ok`, incl. `think`, `gene_getter`, `drug_getter`, `trial_searcher`, `openfda_approval_searcher` y handoff directo de `PMID 42909030` vía `article_getter`) y documentada en `phenocel://docs/biomcp-recipes` y `benchmarks/s4b_mcp_biomcp_e2e.json`.

---

### Fase 5 (Día 5 — Sesiones S5A y S5B): `PhenoCel Spatial Atlas` Zero-GPU, Publicación HF, Packaging PyPI y Lanzamiento v0.1
**Objetivo:** Construir una aplicación web dedicada Zero-GPU de nivel editorial/científico contemporáneo (`S5A`) y completar la publicación pública verificada en Hugging Face Datasets, Hugging Face Spaces (Docker CPU gratuita), GitHub y PyPI bajo Apache 2.0 (`S5B`). Cierra el **Gate 6**.

- **Entregables principales — Sesión S5A (`PhenoCel Spatial Atlas`, Zero-GPU, `$0` GPU):**
  1. `scripts/build_spatial_embeddings.py`: precomputo determinista en CPU de coordenadas 3D (UMAP/PaCMAP sobre el espacio dual de `tahoe_solid` y `k562_aligned`, ~150–300 KB/contexto) sin alterar los 5 artefactos congelados SHA-256 de `v0.1`.
  2. `app/api.py`: backend `FastAPI` fino y *stateless* envolviendo directamente `PhenoCelService` y `render_html_report` (cero duplicación matemática, cero PyTorch, cero vector DB, preservando `ProvenanceBlock`, `ToxicityAlert`, alertas de *soft-clamp* basal y aviso RUO).
  3. `app/web/`: frontend `React + TypeScript + Vite + Tailwind CSS` con estética *computational editorial* (**`Gallery Stone`** claro por defecto / **`Obsidian`** mate puro, monocromo + verde clorofila y bermellón clínico — cero degradados neón IA), *Progressive Disclosure* en 3 capas (`⌘K`, índice rankeado limpio, *Slide-Over Monograph Dossier* con `SmilesDrawer` 2D + `3Dmol.js` conformero 3D bajo demanda, genes *leading-edge*, Enrichr/STRING-db, Copy CLI/Python/MCP y descarga HTML, más pestaña Monografía de Benchmarks 1:1 con `benchmarks/results_v0.1.json`).
  4. **Animaciones y 3D premium (ver `FUNCTIONAL_SPEC.md` §4.3 y `ARCHITECTURE.md` §3.7):** `motion` (`framer-motion`) con muelles críticamente amortiguados (`stiffness: 320, damping: 32, mass: 0.8`), `layoutId` para reordenación física en vivo al filtrar toxicidad/promiscuidad y `prefers-reduced-motion`; `Three.js` + `@react-three/fiber` + `@react-three/drei` + `maath` con `InstancedMesh`/shader GLSL mate (sombreado microscopía + *depth cueing* en `dpr={[1, 2]}`, 60 fps), cámara *fly-to* amortiguada, morphing GPU al Cubo de Decisión 3D (Modo C), trayectorias `CatmullRomCurve3` y Constelación 3D de Genes.
  5. `app/Dockerfile`: build multi-stage portable (Node/Vite → `FastAPI` en puerto `7860`) verificado en local contra `.cache/indices/v0.1/` con suite de tests de API y build frontend limpios.

- **Entregables principales — Sesión S5B (Publicación y Release `v0.1.0` — Cierre de Gate 6):**
  1. Subida versionada de índices `v0.1` (`tahoe_solid` + `k562_aligned`) a **Hugging Face Datasets** (`scripts/build_index_modal.py --stage publish`) y despliegue de `PhenoCel Spatial Atlas` en **Hugging Face Spaces (Docker SDK, tier CPU gratuita 2 vCPU / 16 GB RAM)**.
  2. `README.md` orientado a adopción técnica y científica:
     - Propuesta de valor clara y diagrama resumido (enlazando a `docs/`).
     - Quickstart en 3 comandos (`uvx` / `pip`, configuración MCP en 5 líneas y enlace directo al HF Space).
     - Tablas con los **resultados reales verbatim** de Fase 3 (`MoA Self-Retrieval` global y estratificado, controles positivos y cara a cara simétrico con `SigCom LINCS`, benchmark de cuantización Gate 5 y reversión Modo B en 7 cohortes humanas `CREEDS/GEO` + `Open Targets 26.09`).
     - Capturas/GIF corto (<45 s) mostrando `PhenoCel Spatial Atlas` (Modo A/B/C + 3D + guardrail Szalai) y una sesión real en cliente MCP + reporte HTML.
     - Declaración transparente de alcance y limitaciones de v0.1 (techo ~49%, líneas celulares cubiertas, concentración única `0.5 uM`, naturaleza *in silico*).
  3. Verificación de **Gate 6** y auditoría `scientific-release-gate`: comprobación de nombre (`phenocel` vs `phenocell`), build de `sdist` + `wheel` (`uv build`), auditoría de dependencias del core (cero PyTorch, cero binarios pesados, cero Node/frontend en la wheel Python), publicación en TestPyPI y lanzamiento `v0.1.0` en PyPI + GitHub Release.

- **Definition of Done (DoD — Fase 5):**
  - [x] **(S5A)** `PhenoCel Spatial Atlas` (`app/api.py`, `app/web/`, `app/Dockerfile`, `.dockerignore`, `scripts/build_spatial_embeddings.py`, `app/data/spatial_v0.1/`) compilado y verificado en local contra `.cache/indices/v0.1/` (tests de API + embeddings + build frontend + inspección visual headless *Gallery Stone / Obsidian* en `.cache/s5a/screenshots/` con `0` errores + cero impacto en la wheel core Zero-PyTorch; *nota A5(f): `docker build` real pendiente de encender Docker Desktop en Windows o durante el deploy Docker SDK en S5B*).
  - [x] **(S5B)** Índices `v0.1` accesibles públicamente en Hugging Face Datasets (`blaasshhh/phenocel-indices`, tag `v0.1`) con anclas SHA-256 verificadas desde entorno limpio.
  - [x] **(S5B)** Hugging Face Space (`blaasshhh/phenocel-spatial-atlas`, Docker CPU — HF PRO) activo y respondiendo consultas de los 3 Modos con latencia <1 s por consulta (`server_ms = 10.90–32.96 ms`, `roundtrip_ms = 139.1–512.2 ms`).
  - [x] **(S5B)** `README.md` y documentación en `docs/` consistentes al 100% con los resultados reales de `benchmarks/results_v0.1.json` (sin métricas inventadas ni placeholders).
  - [x] **(S5B)** **Gate 6 cerrado**, paquete `phenocel==0.1.0` (`Apache-2.0`) publicado en PyPI e instalable en un entorno virtual vacío sin GPU en **`11.91 s`** (`< 60 s`, `35` distribuciones Zero-PyTorch) con `phenocel index pull` SHA-256 (`13.59 s`) + consulta Modo A `MTOR -> sirolimus` (`tau=93.10`) verificados en vivo; borrador de GitHub Release y tag `v0.1.0` listos para publicación manual por Alejandro.

---

## 4. Presupuesto de Cómputo y Gestión de Riesgos Operativos

### 4.1 Estimación Realista de Cómputo y Coste en Modal

Modal Starter incluye **\$30/mes en créditos gratuitos** y factura por segundo de GPU (referencia orientativa: L40S ~\$1.95/h, A100-40GB ~\$2.10/h, A100-80GB ~\$2.50/h). Con `google/cellgemma-e4b` (~15.5 GB en `bfloat16`), una sola **L40S (48 GB)** o **A100-40GB/80GB** aloja cómodamente el modelo completo en `bf16` más el KV-cache de lotes amplios.

La magnitud del batch de Fase 2 depende de `n_repeats` (Gate 3) y del tamaño curado del catálogo (Gate 4). Suponiendo un escenario típico de **~2.000 fármacos × 2 contextos (`tahoe_solid` + `k562_aligned`) + ~400 genes (`k562_crispr`) = ~4.400 perturbaciones**, con `n_repeats = 3` (~13.200 generaciones) a `n_repeats = 5` (~22.000 generaciones):

| Fase / Actividad | Volumen estimado | GPU-horas estimadas (L40S / A100) | Coste bruto estimado |
| :--- | :--- | :--- | :--- |
| **Día 1 — Smoke test & Gates 1–3** | ~10 prompts serving + piloto 15 fármacos × 4 configs + varianza | 0.5 – 1.5 h | \$1 – \$4 |
| **Día 2 — Batch `tahoe_solid` + `k562_aligned` + `k562_crispr`** | ~13.200 – 22.000 secuencias (Stage 1 en GPU; Stage 2 en CPU/NumPy) | 4 – 12 h (según Gate 1 y Gate 3) | \$8 – \$30 |
| **Día 3 — Benchmark de cuantización (Gate 5)** | 50 perturbaciones × 3 precisiones (`bf16`, `8-bit`, `4-bit`) | 0.5 – 1.5 h | \$1 – \$4 |
| **Margen de contingencia / re-runs (20%)** | Reprocesado de lotes parciales o ajuste de parámetros | 1 – 3 h | \$2 – \$7 |
| **Total bruto estimado** | — | **6 – 18 GPU-horas** | **\$12 – \$45** |
| **Coste neto esperado (tras \$30 créditos Modal Starter)** | — | — | **~0 € a 15 €** |

> **Palancas de control de coste:**
> 1. **Gate 1 + Gate 3 el Día 1:** medir el *throughput* real y el `max_new_tokens` óptimo antes del batch evita gastar horas en tokens vacíos o motores subóptimos.
> 2. **Modal Volume para pesos:** descargar los 15.46 GB de `google/cellgemma-e4b` una sola vez a un Volume persistente elimina tiempo de arranque frío (*cold start*) en contenedores paralelos.
> 3. **Stage 2 y matriz `drug × drug` en CPU:** el decoder de 12.1 KB y el cálculo de $\tau$ no consumen ni un segundo de GPU.

---

### 4.2 Matriz de Riesgos Técnicos y Mitigaciones

| Riesgo | Probabilidad | Impacto | Mitigación operativa |
| :--- | :--- | :--- | :--- |
| **`vLLM` aún no soporta PLE de `Gemma4ForCausalLM` (`transformers 5.x`) o degrada salida** | Media–Alta | Alto | Gate 1 en Día 1 prueba `vLLM`, `SGLang` y `transformers` batched. Fallback inmediato a `transformers` con batching + `sdpa`/`torch.compile` escalado horizontalmente en 4–8 contenedores Modal en paralelo. |
| **Fallos de RDKit o SMILES malformados/sales en Broad Hub** | Alta | Medio | Pipeline de curación (Día 2) envuelto en captura de excepciones por compuesto, desalado estándar y exportación de descartes a `skipped_entries.jsonl`. Un SMILES inválido **nunca** aborta el batch. |
| **Timeouts o *preemption* durante el batch de 2.000 fármacos en Modal** | Media | Alto | *Checkpointing* incremental cada **100 perturbaciones** en Modal Volume persistente + claves idempotentes por `(context_id, perturbation_id)`. Relanzar el job solo procesa lo pendiente. |
| **`tahoe` renormalizado sobre K562 (`12142->1543` UMIs) pierde señal en controles positivos** | Baja–Media | Alto | Detectado barato en **Gate 2 (Día 1)** con piloto de 15 fármacos. Si `sciplex` o un ajuste de concentración rinde mejor en K562, se pivota antes de ejecutar el batch completo. |
| **Cuantización `4-bit NF4` destruye el ranking fino de ~19.881 tokens de genes** | Media | Medio | Mantener embeddings/lm_head en `bf16` y medir estrictamente con `PDS`/`DES`/Top-50 en **Gate 5 (Día 3)**. Si falla, restringir soporte local oficial a `8-bit`/`bf16` y potenciar Zero-GPU + Modal. |
| **Latencia excesiva o *rate limiting* en APIs gratuitas (`Enrichr`, `Europe PMC`)** | Media | Bajo | Timeout estricto (p. ej. 5 s), caché local en disco de consultas previas y degradación elegante: los resultados centrales del motor (`tau`, `XSum`, `viability_stress_score`) se devuelven siempre offline. |
| **Colisión de nombre en PyPI (`phenocel` ocupado)** | Baja–Media | Bajo | Verificado en **Gate 6** antes de congelar documentación pública; alternativa inmediata `phenocell` preparada y separada del nombre de marca `PhenoCel`. |

---

## 5. Roadmap Post-v0.1

La versión `v0.1` valida la hipótesis central: búsqueda inversa de perturbaciones Zero-GPU, alineada por linaje, calibrada con $\tau$ empírico y lista para agentes MCP. Las versiones siguientes expanden cobertura biológica, precisión farmacológica y ecosistema sin romper los contratos públicos de `v0.1`.

### v0.2 — Profundidad Farmacológica, Selectividad y Ecosistema Agéntico
- **Índices multi-dosis (`baja` vs `alta`):** Precomputar al menos dos concentraciones (p. ej., `0.1 uM` y `1.0 uM` o `5.0 uM`) por fármaco para ofrecer un perfil de **dependencia de dosis**, separando efectos primarios sobre la diana de respuestas secundarias de toxicidad.
- **Línea no tumoral de selectividad terapéutica:** Incorporar un contexto no canceroso (`rpe1` epitelial no transformada y/o `parse` PBMC inmunes) para calcular un índice de **ventana terapéutica *in silico*** (efecto deseado en tumor vs perturbación mínima en célula sana).
- **Perturbaciones combinatorias (2 fármacos o 2 genes):** Exponer simulación y búsqueda de combinaciones de dos perturbaciones (sinergia, aditividad o rescate) aprovechando la concatenación nativa de bloques de `google/cellgemma-e4b`.
- **Registro en ecosistemas de agentes científicos:** Publicar manifiestos y adaptadores oficiales de PhenoCel como herramienta integrable en **Biomni** y **ToolUniverse**, ampliando las recetas composables ya validadas con **BioMCP**.

### v0.3+ — Plataforma Multi-Modelo (*Virtual Cell Agnostic*) y Decoders Propios
- **Arquitectura multi-modelo:** Desacoplar completamente el backend de simulación para soportar modelos *virtual cell* adicionales —priorizando **STATE** (Arc Institute) y futuras familias abiertas— reutilizando exactamente el mismo contrato de herramientas `phenocel-mcp`, formato de índice y calibración $\tau$, permitiendo incluso consensos *ensemble* entre modelos.
- **Utilidad opcional de entrenamiento de `ExpressionDecoder` propios:** Proveer un subcomando opcional (`phenocel[train]`) para entrenar decoders ligeros (arquitectura MLP `~12 KB` exportable a `safetensors`) sobre datasets `.h5ad` propios de laboratorios o líneas celulares específicas, manteniendo intacta la separación Zero-GPU del paquete principal.
