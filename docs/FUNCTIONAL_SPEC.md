# PhenoCel — Especificación Funcional de Producto (`v0.2`)

> **Documento:** Especificación Funcional de Producto (`WHAT` & `WHY`)  
> **Versión objetivo:** `v0.2.0` (Open-Source, Licencia Apache 2.0) — *la especificación congelada de `v0.1.0` permanece en el tag git `v0.1.0` (`acd7ff3`)*  
> **Documentos relacionados (sin solapamiento):** [DESIGN_DECISIONS_v0.2.md](./DESIGN_DECISIONS_v0.2.md) (ADRs `ADR-001`–`ADR-008`) · [SCIENTIFIC_METHODOLOGY.md](./SCIENTIFIC_METHODOLOGY.md) (algoritmos, matemática Tara, consenso, espacio funcional y validación) · [ARCHITECTURE.md](./ARCHITECTURE.md) (Pack v2, DAG, esquemas, MCP endurecido y `Agent Plugins 1.0`) · [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) (sesiones `V2-S0`–`V2-S8` y roadmap `v0.3–v1.0`)

---

## 1. Visión, Posicionamiento e Identidad de Producto

### 1.1 Qué es PhenoCel (`v0.2`)

**PhenoCel** es un motor abierto (*open-source*, Apache 2.0), ligero, local/privado, comercialmente limpio y agnóstico al modelo para **cribado farmacotranscriptómico inverso** (*Experimental-First, Virtual-Cell-Extended*).

Frente a las plataformas históricas en la nube (atadas a APIs rotas, licencias no comerciales o dosis pan-tóxicas únicas de `10 uM`) y frente al espejismo de sustituir experimentos reales por predicciones sintéticas de *virtual cells* (cuyo SOTA en *Virtual Cell Challenge 2026* sigue en `0.440`), PhenoCel unifica bajo una única gramática determinista y calibrada:

1. **Capa 1 — Evidencia Experimental Directa (`experimental_direct`, protagonista de `v0.2`):** packs locales modulares sobre atlas experimentales de genoma completo y comercialmente limpios (**`Tahoe-100M` `CC0-1.0`** multi-dosis y multi-línea, **`Replogle K562 & RPE1` `CC-BY-4.0`**, **`EmeraldBay` `CC-BY-4.0`** con viabilidad real a 5 días), más importación local en 1 comando de **`LINCS L1000`** desde GEO (`phenocel pack import lincs`, 33K+ compuestos sin redistribuir CLUE) y compilación privada de los datos del propio laboratorio (`phenocel pack build`, compatible con `ArcInstitute/cell-eval2`).
2. **Capa 2 — Transferencia Estadística CPU (`statistical_transfer_cpu`, planificada en `v0.3` tras `V3-Gate-G`):** transferencia lineal/estadística en milisegundos sin GPU (estilo `tahoebio/Rhaister`, `Apache-2.0`) a contextos celulares no medidos, reservada en el contrato de esquemas ya desde `v0.2`.
3. **Capa 3 — *Virtual Cells* GPU Enchufables (`virtual_cell_gpu`, disponible en `v0.2` como plugin opcional):** modelos fundacionales como **`google/cellgemma-e4b` (`Apache-2.0`)**, estrictamente reservados a lo que ningún atlas experimental contiene todavía (moléculas nuevas/SMILES propietarios, curvas de dosis no ensayadas o combinaciones *on-demand*), y siempre etiquetados de forma explícita para no mezclarse nunca en silencio con datos de laboratorio húmedo.

### 1.2 Principio Rector y Puntos Dulces Operativos

Toda funcionalidad de `v0.2` se evalúa bajo un único filtro: **«¿Esto mejora de verdad las decisiones biológicas que puede tomar un científico o un agente —o solo mejora una métrica técnica/estética?»**

- **CPU primero, GPU opcional:** explorar, puntuar con consenso multi-línea, inferir actividad de vías *offline* y auditar packs experimentales funciona en **CPU puro (`<1 s` estándar, `2–10 s` en análisis profundos)** en cualquier portátil de `16 GB` RAM sin PyTorch, Docker, DuckDB ni bases vectoriales externas.
- **Privacidad *air-gapped* por defecto:** las firmas de pacientes, ensayos confidenciales de farma y listas de genes **nunca salen de la máquina local** salvo que el usuario active explícitamente enriquecimiento externo (`--enrichment enrichr|gprofiler|europepmc`).
- **Comercialmente limpio por defecto:** toda descarga por defecto es **`commercial_safe`** (`CC0`/`CC-BY-4.0`/`MIT`/`Apache-2.0`/Dominio Público). Los recursos no comerciales (`Parse 10M PBMC`, `Broad Hub 20200324`, `STATE`, `AlphaFold Kinome`) quedan estrictamente aislados como `academic_nc` opt-in o recetas externas.
- **Honestidad epistémica (Regla de Tara + Abstención):** distinguir siempre **`not_measured`** de **`0.0`**, nunca sustituir silenciosamente un dataset por otro, y emitir **`Abstain / Low Signal`** cuando la cobertura génica, el rango dinámico o la señal estadística no justifican un ranking.

### 1.3 Posicionamiento Composable en el Ecosistema BioAI (2026)

- **Lo que PhenoCel SÍ posee:** compilación y gestión de packs experimentales/privados (`Pack v2`), puente offline de IDs biológicos (`HGNC`/`Ensembl`/`UniProt`/`Entrez`), ingesta de tablas bioinformáticas reales (`.h5ad`, `DESeq2`, `edgeR`, `limma`, `scanpy`, `cell-eval2`), cribado inverso cuantitativo con consenso multi-línea, espacio funcional offline (`ULM`/`WMean`), guardrails de viabilidad/citotoxicidad/abstención, plugin opcional *virtual cell* (`CellGemma`), SDK Python, CLI compacto, MCP v2 endurecido y `SKILL.md` (`Agent Plugins 1.0`).
- **Lo que PhenoCel NO reinventa:** no duplica gateways clínicos/bibliográficos/regulatorios (**BioMCP**), ni plataformas de fosfoproteómica estructural (**AlphaFold Kinome**), ni suites completas de preprocesamiento single-cell (`scanpy`/`Seurat`). En su lugar, entrega identificadores canónicos (`HGNC`, `Ensembl`, **`UniProt`**, `Entrez`, `SMILES`, `InChIKey`) y recetas listas para encadenarse con ellos.

---

## 2. Perfiles de Usuario (Personas) y Flujos de Valor

| Persona | Dolor diario real | Superficie principal | Flujo de valor con PhenoCel `v0.2` |
| :--- | :--- | :--- | :--- |
| **1. Bioinformático / Científico Computacional** *(Academia o wet-lab partner)* | Tiene una tabla `DESeq2`/`edgeR` o un `.h5ad` con IDs `ENSG...` o alias antiguos y quiere buscar reversores o fenocopias sobre datos experimentales reales en local sin peleas de instalación ni subir datos confidenciales. | SDK Python (`import phenocel as pc`), CLI y Reporte HTML compacto | `pip install phenocel` (~12 s CPU), pasa su archivo `DESeq2`/`.h5ad` directamente (`pc.reverse("deseq2_results.csv", pack="tahoe_100m_full", indication="oncology")`), obtiene consenso entre líneas celulares, vías revertidas 100% offline, viabilidad real (`EmeraldBay`/`PRISM`) y un `.to_dataframe()` o reporte HTML listo para revisar con biólogos. |
| **2. Equipo Biotech / Farma (`commercial_safe`)** | Necesita auditar licencias comerciales sin contaminación `CC-BY-NC`/`CC-BY-SA`, proteger IP (*air-gapped*) y combinar atlas públicos con pantallas internas privadas o moléculas químicas inéditas. | `phenocel pack build`, SDK Python, CLI `--json` y Plugin Capa 3 opt-in | Usa exclusivamente packs `commercial_safe` (`Tahoe`, `Replogle`, `EmeraldBay`, `Open Targets`, `FDA Orange Book`, `DepMap/PRISM`), compila sus propios datos privados en local con `phenocel pack build`, opera 100% *air-gapped* y conecta un endpoint privado de Capa 3 solo para análogos SMILES inéditos. |
| **3. Desarrollador / Agente BioAI** *(Claude Code, Cursor, T3 Code, Biomni, ToolUniverse)* | Los MCPs pesados saturan su ventana de contexto con cientos de miles de tokens, devuelven falsos positivos sobre ruido y carecen de skills de cribado inverso confiables. | `SKILL.md` (`Agent Plugins 1.0`), `phenocel-mcp` v2 y CLI `--json` | Instala el plugin en 1 comando, consulta `list_packs`, ejecuta búsquedas inversas con respuestas compactas (handles en vez de arrays de 19K genes), respeta `ConfidenceStatus` (`abstain` sin inventar candidatos) y encadena automáticamente hacia **BioMCP** y **AlphaFold Kinome** vía `UniProt`/`InChIKey`. |

> **Nota sobre `PhenoCel Spatial Atlas` (`app/`):** La aplicación web 3D de `v0.1` permanece en el repositorio en estado **`frozen-v0.1`** (y desplegada en HF Spaces sobre `phenocel==0.1.0`) como escaparate visual legado, fuera del alcance de desarrollo activo y del CI de `v0.2` (`ADR-008`).

---

## 3. Capacidades Funcionales Core (`v0.2`)

### 3.1 Gestión de Packs (`pack list`, `pack pull`, `pack build`, `pack import`)

- **Registro dinámico sin contextos *hardcodeados*:** sustituye el literal fijo `ContextId = Literal["tahoe_solid", "k562_aligned"]` por un registro abierto de **Packs v2** descubribles vía `list_packs`.
- **Packs oficiales `commercial_safe` (`v0.2`):**
  - `tahoe_100m_full` (`CC0-1.0`): genoma completo (`pdex`/`PyDESeq2` `log2FC`), multi-dosis (`0.05`, `0.5`, `5.0 uM`) y estadísticas multi-línea sobre 50 líneas celulares de tumor sólido.
  - `replogle_k562` (`CC-BY-4.0`): Perturb-seq CRISPRi en leucemia mieloide K562 (tumoral).
  - `replogle_rpe1` (`CC-BY-4.0`): Perturb-seq CRISPRi en epitelio retiniano RPE1 (no tumoral, para contexto de ventana terapéutica/selectividad).
  - `emeraldbay` (`CC-BY-4.0`): 52 líneas × 91 tratamientos incluyendo combinaciones y fenotipo de **viabilidad real a 5 días**.
- **Amplitud local y BYO:**
  - `phenocel pack import lincs`: descarga y compila localmente desde GEO público (`GSE92742`/`GSE70138`) un pack v2 de `33K+` compuestos (`license_tier="local_import_only"`), resolviendo la brecha de 379 fármacos de Tahoe sin redistribuir CLUE.
  - `phenocel pack build`: compila cualquier tabla DE propia del laboratorio (incluyendo tablas DE sin umbral estándar de **`ArcInstitute/cell-eval2`** o salidas `DESeq2`/`edgeR`/`.h5ad`) en un Pack v2 local con validación de esquemas, puente de IDs y matriz nula empírica propia.
- **Compatibilidad hacia atrás:** lectura transparente de los índices `v0.1` (`tahoe_solid`, `k562_aligned`) etiquetados automáticamente como `evidence_tier="virtual_cell_gpu"` y `license_tier="academic_nc"` (por su procedencia de metadatos Broad Hub).

### 3.2 Ingesta Bioinformática Real y Puente Offline de Identificadores (`phenocel.ids` + `phenocel.io`)

- **Entradas soportadas de fábrica:**
  1. Listas planas (`up_genes`, `down_genes`).
  2. Tablas cuantitativas (`CSV`/`TSV`/`Parquet`) de **`DESeq2`**, **`edgeR`**, **`limma`**, **`scanpy.tl.rank_genes_groups`** y **`ArcInstitute/cell-eval2`** conservando `log2FC`, estadístico (`stat`/`t`) y `padj`.
  3. Archivos **`.h5ad`** (`AnnData` moderno y legacy `var/__categories`, leídos vía `h5py` *lazy* sin requerir `scanpy`/`anndata` en el core).
- **Puente offline de identificadores (`phenocel.ids`):** mapea de forma determinista y sin red entre **símbolos HGNC oficiales**, **alias históricos** (`PDL1` → `CD274`, `MLL` → `KMT2A`, `H3F3A` → `H3-3A`, etc.), **`Ensembl` (`ENSG...`)**, **`UniProt`** (clave para integración con `AlphaFold Kinome` y proteómica) y **`Entrez` (`NCBI Gene ID`)**. Reporta de manera auditable genes mapeados, ambiguos y no resueltos.

### 3.3 Los 3 Modos de Cribado Inverso (Evolucionados en `v0.2`)

#### Modo A — Descubrimiento de Fenocopias (`Gen/Perturbación → Fármaco`, $\tau > 0$)
- **Objetivo:** Dada una perturbación genética (CRISPRi de `replogle_k562` / `replogle_rpe1`, firma genética externa o perturbación BYO), identificar fármacos en un pack compatible cuya respuesta transcripcional reproduzca el fenotipo.
- **Reglas funcionales `v0.2`:**
  - Evaluación estricta sobre la intersección génica medida (Regla de Tara: los genes no medidos en la perturbación o en el pack químico se enmascaran, nunca se rellenan con `0.0`).
  - Exposición del **consenso multi-línea** (`n_lines_measured`, `n_lines_supporting`, concordancia de signo), dosis evaluada (`0.05`/`0.5`/`5.0 uM`), **BH-FDR empírico** y opción de **colapso por *scaffold* Murcko / MoA** para evitar rankings saturados por análogos casi idénticos.
  - Exposición explícita de `EvidenceTier`, `LicenseTier`, `ConfidenceStatus` y metadatos normalizados (`HGNC`, `Ensembl`, **`UniProt`**, `SMILES`, `InChIKey`, fase clínica `Open Targets`/`FDA Orange Book`).

#### Modo B — Reversión de Firma Patológica (`Enfermedad → Fármaco`, $\tau < 0$)
- **Objetivo:** Dada una firma diferencial de enfermedad (lista o tabla cuantitativa `DESeq2`/`.h5ad`), priorizar moléculas que inviertan el programa transcripcional patológico.
- **Reglas funcionales `v0.2`:**
  - **Scoring cuantitativo continuo ponderado** que aprovecha magnitudes `LFC`/`t-stat` de la consulta (validado por `V2-Gate-F`) + modo complementario de **espacio funcional offline (`ULM`/`WMean`)** para mejorar transferencia *bulk RNA-seq paciente ↔ single-cell*.
  - **Política de indicación explícita (`indication_context`):** `oncology` | `non_oncology` | `unspecified`. En `oncology`, las alertas de citotoxicidad/viabilidad se muestran de forma transparente sin eliminar por defecto antineoplásicos activos; en `non_oncology`, se advierte con mayor énfasis sobre pérdida de viabilidad (`EmeraldBay`/`PRISM`) y estrés agudo Szalai.
  - **Consenso entre líneas celulares** (reportando explícitamente cuántas líneas del tejido/pan-sólido fueron medidas y cuántas soportan reversión; si el usuario pide un tejido con 0 líneas o < umbral mínimo, avisar o abstenerse — nunca sustituir silenciosamente).
  - Desglose transparente de genes revertidos, genes agravados, vías funcionales revertidas (100% offline por defecto), `ConfidenceStatus` / `Abstain` y `ProvenanceBlock` raíz.

#### Modo C — Modulación de Diana Específica (estilo CAR-T / Antígeno de Superficie)
- **Objetivo:** Dado uno o varios genes diana y dirección deseada (`up` o `down`), identificar moléculas con efecto fuerte y específico sobre la diana minimizando la carga colateral *off-target*.
- **Reglas funcionales `v0.2` (cerradas en Gate D1):**
  - Puntuación moderada con *shrinkage* $s_0 = \operatorname{mediana}(\text{RMS}_{\text{off}})$, umbral de efecto mínimo `|LFC| >= delta_min` y guarda de coherencia de signo (cuando exista Stage 1).
  - Expresión basal `float16` embebida en todo Pack v2 con distinción explícita **Regla de Tara**: `basal_status="not_measured"` frente a `basal_status="measured"` con `basal_mean_expr=0.0` (p. ej. `EGFR` en K562).
  - **`Abstain / Low Signal` automático** ante rango dinámico insuficiente (`low_dynamic_range_alert`, p. ej. `GPNMB:up` en condiciones sin señal real) — nunca devolver `tau = +100` sobre un compuesto inerte.
  - **Aviso mecanicista obligatorio (Gate D1, `EGFR AUROC=0.5183`):** declarar explícitamente en toda salida Modo C que **la modulación de mRNA de un único gen NO equivale a inhibición enzimática directa (p. ej. TKIs como erlotinib/osimertinib/gefitinib)**; para inhibidores enzimáticos, recomendar Modo A (fenocopia del *knockdown*) o Modo B (reversión de la firma de vía downstream).

### 3.4 Capacidades Transversales: Explicación Offline (`explain`) y Simulación Capa 3 (`simulate`)

- **`explain` ($O(1)$, Modos A, B y C, *air-gapped* por defecto):**
  - Explica cualquier par consulta–candidato (incluyendo **Modo C**, no soportado en `v0.1`) en $O(1)$ sin re-puntuar todo el catálogo.
  - Ejecuta por defecto enriquecimiento funcional **100% offline** (`enrichment_provider="offline"`) mediante `phenocel.functional` (`ULM`/`WMean` sobre vías comercialmente limpias) + metadatos locales (`Open Targets` / `FDA Orange Book` / `DepMap PRISM` / `EmeraldBay`).
  - Conectores externos (`enrichr`, `gprofiler`, `europepmc`) estrictamente **opt-in**, mostrando aviso de privacidad cuando se habilitan.
- **`simulate` (Capa 3 `virtual_cell_gpu`, opt-in):**
  - Desacoplado tras el protocolo agnóstico `PerturbationPredictor` con **`google/cellgemma-e4b` (`Apache-2.0`)** como Plugin #1 (remoto HTTP Modal o GPU local `[inference-local]`).
  - Etiquetado siempre `evidence_tier="virtual_cell_gpu"` y `domain_status` explícito (`in_distribution` vs `zero_shot_OOD`), respetando las conclusiones de Gates B/C (dosis-respuesta en sólidos, `RPE1` CRISPRi, dual-drug con aviso *wet-lab* requerido) y la política derivada de **`V2-Gate-B3` (`COMPOUND_001`)** para SMILES anónimos.

---

## 4. Superficies de Producto y Recetas de Composición Agéntica

### 4.1 SDK Python Ergonómico (`import phenocel as pc`) y CLI (`phenocel`)

- **API Python de primer nivel:**
  ```python
  import phenocel as pc

  packs = pc.list_packs()
  res = pc.reverse("deseq2_tumor_vs_normal.csv", pack="tahoe_100m_full", indication="oncology")
  df = res.to_dataframe()  # pyarrow/pandas lazy
  exp = pc.explain(res, candidate_id=res.results[0].perturbation_id)
  ```
- **CLI sobria con `--json` compacto:**
  - `phenocel pack list | pull | build | import lincs | inspect`
  - `phenocel search` (Modo A), `phenocel reverse` (Modo B), `phenocel target` (Modo C)
  - `phenocel explain`, `phenocel simulate` (Capa 3 opt-in), `phenocel export-report`
  - `phenocel serve-mcp` (`--transport stdio|streamable-http`)

### 4.2 Servidor MCP v2 Endurecido (`phenocel-mcp`) y `Agent Plugins 1.0` (`SKILL.md`)

- **7 herramientas MCP compactas y seguras:**
  1. `list_packs` — Inventario real de packs locales/remotos con `evidence_tier`, `license_tier`, cobertura de genes/dosis/líneas y SHA-256 (Regla de Tara: sin sustitución silenciosa).
  2. `search_phenocopies` (Modo A)
  3. `reverse_disease_signature` (Modo B)
  4. `find_target_modulators` (Modo C)
  5. `explain_match` ($O(1)$, Modos A/B/C, offline por defecto)
  6. `simulate_perturbation` (Capa 3 opt-in; devuelve resumen compacto + **`artifact_id` handle**, nunca arrays crudos de `19,720 × 3` floats)
  7. `export_report` (acepta `artifact_id` o handle, escribe **exclusivamente** en el directorio *sandbox* configurado sin *path traversal*)
- **Recursos MCP de solo lectura:** `phenocel://packs/catalog`, `phenocel://packs/{pack_id}/metadata`, `phenocel://docs/tara-and-guardrails`, `phenocel://docs/agent-recipes` (incluyendo **BioMCP** y **AlphaFold Kinome**).
- **Empaquetado `Agent Plugins 1.0`:** el repositorio publica una skill consumible por agentes en `skills/phenocel/` (`SKILL.md`, `DECLARED-USE-CASE.md`, `backtests.md`, `references/honest-limits.md`, `references/thresholds.md`, `references/alphafold-kinome-recipe.md`, `sample/ground-truth.yaml`) + `.mcp.json` para instalación en 1 comando.

### 4.3 Recetas Oficiales de Composición Multi-Agente

#### Receta 1 — Reposicionamiento de Firma Clínica (`PhenoCel` → `BioMCP`)
1. El agente consulta `phenocel-mcp:list_packs` y selecciona `tahoe_100m_full` (o un pack local `lincs`/BYO).
2. Invoca `reverse_disease_signature` con la tabla `DESeq2` o firma de enfermedad e `indication_context="oncology"` (o `"non_oncology"`). Si `confidence.status == "abstain"`, el agente se detiene e informa el motivo estructurado sin inventar fármacos.
3. Para los Top-3 candidatos con alto consenso multi-línea, llama a `explain_match` (100% offline por defecto: vías `ULM`/`WMean` revertidas, viabilidad `EmeraldBay`/`PRISM` y Szalai).
4. Pasa los nombres canónicos, `InChIKey` y dianas `HGNC`/`UniProt` a **`BioMCP`** (`think` → `drug_getter`, `trial_searcher`, `openfda_approval_searcher`, `article_searcher`) para validar ensayos clínicos activos, seguridad y literatura.
5. Exporta el dossier compacto con `export_report(artifact_id=...)`.

#### Receta 2 — Modulación de Antígeno / Diana de Superficie (`PhenoCel` Modo C → `BioMCP`)
1. Invoca `find_target_modulators(target_genes=["GPNMB"], direction="up", pack_id=...)`.
2. Comprueba obligatoriamente `target_basal_summaries` (`basal_status == "measured"` vs `"not_measured"`, `low_dynamic_range_alert`, `confidence.status`). Si el motor emite `abstain`, **no** fuerza un candidato; recomienda un pack/línea celular donde la diana sea expresada y modulable.
3. En candidatos válidos, audita carga *off-target* y viabilidad antes de consultar seguridad/antecedentes en **`BioMCP`**.

#### Receta 3 — Encadenamiento Fosfoproteómica ↔ Transcriptómica ↔ Clínica (**`AlphaFold Kinome` ↔ `PhenoCel` ↔ `BioMCP`**)
> **Valor biológico:** Conecta la **actividad estructural de fosforilación de Ser/Thr quinasas** (`AlphaFold Kinome`, Google DeepMind, API REST `alphafold.ebi.ac.uk`, 372 Ser/Thr quinasas × 211,888 fosfositios humanos) con el **cribado farmacotranscriptómico inverso** (`PhenoCel`, habilitado nativamente por `UniProt` en `gene_metadata.parquet`) y la **evidencia clínica/regulatoria** (`BioMCP`).

- **Flujo 3A — Aguas arriba (`CPTAC` / Fosfoproteómica + `AlphaFold Kinome` → `PhenoCel`):**
  1. A partir de fosfositios diferenciales de un tumor/cohorte (p. ej. `CPTAC`), el agente consulta la API externa de `AlphaFold Kinome` para inferir qué **Ser/Thr quinasa** está hiperactiva (obteniendo su `UniProt` y símbolo `HGNC`, p. ej. `MTOR`/`P42345`, `AURKB`/`Q96GD4`, `PLK1`/`P53350`, `CDK4`/`P11802`).
  2. Pasa el `UniProt`/`HGNC` directamente a **`PhenoCel`** (`search_phenocopies` sobre `replogle_k562`/`replogle_rpe1` → `tahoe_100m_full`, o `reverse_disease_signature` con la firma transcripcional downstream de la misma cohorte) para descubrir inhibidores o degradadores selectivos que fenocopien el silenciamiento de la quinasa o reviertan su programa transcripcional.
  3. Valida selectividad vs pan-citotoxicidad (`EmeraldBay`/`PRISM` + Szalai) y encadena a **`BioMCP`** para ensayos clínicos.
- **Flujo 3B — Aguas abajo (`PhenoCel` → `AlphaFold Kinome` → `BioMCP`):**
  1. **`PhenoCel`** prioriza un inhibidor dirigido a una **Ser/Thr quinasa** expresada (Modo A o Modo B) y devuelve automáticamente el **`uniprot_id`** de la(s) diana(s) junto a `smiles_canonical`/`inchikey` y vías revertidas.
  2. El agente verifica que la diana pertenece a las **372 Ser/Thr quinasas** y consulta **`AlphaFold Kinome`** con ese `uniprot_id` para proponer **fosfositios sustrato de alta confianza como biomarcadores farmacodinámicos de *target engagement*** para el experimento de validación *wet-lab* (p. ej., Western blot/fosfo-MS tras dosificación).
  3. Opcionalmente aplica un **reranking contextual suave** (patrón AFK, sin eliminar candidatos del ranking calibrado de PhenoCel) si existe evidencia proteómica emparejada, y consulta ensayos/seguridad en **`BioMCP`**.
- **Guardrails obligatorios de la Receta `AlphaFold Kinome` (no negociables):**
  1. **Cobertura estrictamente Ser/Thr (`0` tirosina quinasas):** `AlphaFold Kinome` **NO cubre tirosina quinasas** (`EGFR`, `ABL1`, `ALK`, `VEGFR`/`KDR`, `JAK1/2/3`, `MET`, `BTK`, `SRC`). El agente y `SKILL.md` DEBEN verificar la familia de la quinasa antes de invocar AFK y abstenerse de consultar AFK para dianas TK.
  2. **Frontera legal `CC BY-NC 4.0`:** `AlphaFold Kinome` tiene licencia estrictamente **no comercial (`CC BY-NC 4.0`)**. PhenoCel **nunca** empaqueta, cachea para redistribución ni incorpora datos de AFK dentro de sus packs `commercial_safe` (`Apache-2.0`); la integración es únicamente por encadenamiento externo opt-in en tiempo de ejecución del agente, mostrando un aviso explícito de restricción no comercial cuando un usuario industrial activa esta receta.

#### Receta 4 — Integración en Ecosistemas Autónomos (`Biomni` / `ToolUniverse` / `claude-scientific-skills`)
`phenocel` expone CLI determinista + `SKILL.md` + `phenocel-mcp` fino, cubriendo el hueco verificado de cribado inverso comercialmente limpio frente a conectores heredados rotos de CLUE.

### 4.4 Reporte HTML Autocontenido Compacto (`~500` LOC)

En `v0.2` (`V2-S6`), el monolito heredado de `4,763` líneas se reemplaza por un generador modular en stdlib Python puro (~`500` LOC, cero Jinja2/CDN/red) que muestra con máxima claridad editorial:
- Banner **Research-Use-Only**, `EvidenceTier`, `LicenseTier` y estado **`ConfidenceStatus`** (destacando visualmente `Abstain / Low Signal` cuando corresponda).
- Tabla de candidatos con $\tau$, BH-FDR, **consenso multi-línea (`n_lines_supporting / n_lines_measured`)**, dosis, viabilidad real (`EmeraldBay`/`PRISM` o badge explícito **`Not measured`**) y Szalai desglosado (`acute_stress_z`, `prolif_arrest_z`).
- Vías funcionales revertidas/enriquecidas 100% offline (`ULM`/`WMean`), genes *leading-edge*, basal Modo C (`measured` vs `not_measured`), enlaces directos seguros a **STRING-db** y **Open Targets**, y bloque único de `ProvenanceBlock`.

---

## 5. Guardrails Científicos y Legales Obligatorios (Todas las Superficies)

Ninguna salida de Python SDK, CLI, MCP o HTML puede omitir ni silenciar los siguientes guardrails:

1. **Aviso *Research-Use-Only* (RUO):** herramienta de priorización de hipótesis de investigación básica y preclínica; no apta para diagnóstico ni decisión clínica; requiere validación *wet-lab*.
2. **Etiquetado explícito `EvidenceTier` y `LicenseTier`:** distinguir en todo momento `experimental_direct`, `statistical_transfer_cpu` y `virtual_cell_gpu`, así como `commercial_safe`, `local_import_only` y `academic_nc`.
3. **Regla de Tara (`not_measured` ≠ `0.0`) y cero sustitución silenciosa:** todo dato ausente se etiqueta `not_measured` (`null`/`None`) con cobertura real (`n_genes_measured`, `n_lines_measured`), nunca imputado a `0.0` ni sustituido por otro pack/tejido sin orden explícita.
4. **`ConfidenceStatus` y Abstención Honesta (`Abstain / Low Signal`):** toda respuesta declara `high | moderate | low | abstain` + razones auditables. Prohibido devolver `tau = ±100` sobre ruido o rango dinámico vacío.
5. **Viabilidad Real + Szalai Indicación-Consciente + Promiscuidad:** nunca ocultar citotoxicidad ni excluir antineoplásicos silenciosamente en `oncology`; desglosar `acute_stress_z` y `prolif_arrest_z` junto a viabilidad experimental cuando esté medida.
6. **Guardrails Modo C y Capa 3:** aviso obligatorio *«mRNA knockdown ≠ inhibición enzimática TKI»* en Modo C; aviso `zero_shot_OOD`, `precision_warning` (cuantización), meseta de toxicidad a `5.0 uM` y `wet_lab_combinatorial_ground_truth_benchmarked=False` en simulaciones de `CellGemma`.
7. **Privacidad *air-gapped* por defecto:** cero tráfico de red saliente hacia servicios de enriquecimiento de terceros salvo opt-in explícito con aviso de privacidad.

---

## 6. Alcance Estricto `v0.2.0` vs. Diferido a `v0.3+`

| En Alcance (`v0.2.0`) | Diferido explícitamente (`v0.3.0+`) |
| :--- | :--- |
| Capa 1 completa: `Tahoe-100M` genoma completo (`pdex`/`PyDESeq2`), `Replogle K562 & RPE1`, `EmeraldBay` + `pack import lincs` + `pack build` (`cell-eval2`). | Capa 2 (`Rhaister` CPU) — diferida a `v0.3.0` sujeta a `V3-Gate-G`. |
| Pack v2 (`mmap` + Parquet), Regla de Tara (`not_measured != 0.0`), 3 niveles de licencia + `THIRD_PARTY_LICENSES.md`. | Modelos *virtual cell* adicionales (académicos NC opt-in) y comparador multi-modelo `phenocel eval` (*Virtual Cell Reality Check*). |
| Scoring cuantitativo + consenso multi-línea + BH-FDR + colapso *scaffold* + espacio funcional offline (`ULM`/`WMean`) + viabilidad real (`EmeraldBay`/`PRISM`) + Modo C moderado + abstención (validados por `V2-Gate-F`). | Combinatorias *wet-lab* benchmarkeadas (`EmeraldBay`/`Norman`) y redes causales GNN (`PDGrapher`, `v0.4+`) o capas de morfología (`JUMP-CP`). |
| Plugin Capa 3 `CellGemma` desacoplado tras `PerturbationPredictor` + cierre de `V2-Gate-B3` (`COMPOUND_001`). | Clonación o entrenamiento de redes neuronales tipo `v-scores` (`DrugReflector`, NC). |
| SDK `import phenocel as pc`, I/O `.h5ad`/DESeq2 + IDs `HGNC/Ensembl/UniProt/Entrez`, CLI `--json`, MCP v2 endurecido (`list_packs` + handles + sandbox + $O(1)$ + *air-gapped*), `SKILL.md` / `Agent Plugins 1.0`, receta `AlphaFold Kinome` + `BioMCP`, reporte HTML compacto (~500 LOC) y CI + *biological sanity gates*. | Desarrollo nuevo sobre `app/` (permanece `frozen-v0.1` en el repo durante `v0.2`), PRs a `claude-scientific-skills` / `ToolUniverse` y manuscrito JOSS/bioRxiv. |
