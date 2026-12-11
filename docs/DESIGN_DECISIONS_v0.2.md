# PhenoCel — Registro de Decisiones de Diseño `v0.2` (`DESIGN_DECISIONS_v0.2.md`)

> **Propósito:** Fijar de forma auditable y trazable 1:1 a la evidencia empírica (`benchmarks/results_v0.1.json`, `benchmarks/v2_gates_a_d_e.json`, `benchmarks/v2_gates_b_c.json` y el ecosistema BioAI a diciembre de 2026) el **PORQUÉ** de la redirección de **PhenoCel** para el ciclo `v0.2`–`v1.0`, evitando reabrir debates ya resueltos.
>
> **Estado base de referencia:** `phenocel==0.1.0` publicado en PyPI/HF (`v0.1.0` `acd7ff3`, `V2-G1` `b692fc3`, `V2-G2` `c26a437`). Todas las decisiones siguientes fueron alineadas y aprobadas en la sesión **`V2-D0`** (`2026-12-11`).

---

## Resumen Ejecutivo de ADRs

| ADR | Decisión cerrada | Versión objetivo | Evidencia raíz |
| :---: | :--- | :---: | :--- |
| **`ADR-001`** | Redirección *Experimental-First, Virtual-Cell-Extended* y contrato de 3 `EvidenceTier` (`v0.2` = Capa 1 + `CellGemma` desacoplado; `v0.3` = Capa 2 `Rhaister` CPU) | `v0.2.0` / `v0.3.0` | `results_v0.1.json`, Gates `A–E`, VCC 2026 (`0.440`) |
| **`ADR-002`** | Puntos dulces operativos en lugar de dogmas `v0.1` (`<1 s`/`2–10 s` CPU, packs modulares `100–600 MB` `mmap`/Parquet, sin `duckdb` ni Vector DBs) | `v0.2.0` | Gate E (`cell_eval` vs genoma completo), auditoría forense `v0.1` |
| **`ADR-003`** | Datos de profundidad + amplitud (`Tahoe` genoma completo `pdex`/`PyDESeq2` + `Replogle` + `EmeraldBay` + `pack import lincs` + `pack build`) y **Regla de Tara (`not_measured != 0.0`, cero sustitución silenciosa)** | `v0.2.0` | Gate E (`78.15%` pérdida CREEDS en 2k-HVG, `ρ=0.9830`), Tara `public-tool-contract.md`, `V2-G1` WARN #2 |
| **`ADR-004`** | Política estricta de licencias en 3 niveles (`commercial_safe` / `local_import_only` / `academic_nc`) + `THIRD_PARTY_LICENSES.md` | `v0.2.0` | Gate E5 (`Parse` conflicto `CC-BY-NC-4.0`, `Broad Hub` RUO), `STATE` dual restrictiva, `ChEMBL` `CC-BY-SA` |
| **`ADR-005`** | Motor estadístico `v0.2`: scoring cuantitativo + consenso multi-línea + BH-FDR + espacio funcional offline (`ULM`/`WMean`) + viabilidad real (`EmeraldBay`/`PRISM`) + Szalai por indicación + Modo C moderado + **`Abstain / Low Signal`** (validado por **`V2-Gate-F`**) | `v0.2.0` | Gates `D` y `E`, `AlphaFold Kinome` calibración, `V2-Gate-F` (`$0` CPU) |
| **`ADR-006`** | `google/cellgemma-e4b` (`Apache-2.0`) como Plugin #1 opcional de Capa 3 tras protocolo agnóstico + ejecución inmediata de **`V2-Gate-B3` (`COMPOUND_001`)** | `v0.2.0` | Gates `1–5`, `A`, `B`, `C`; hueco pendiente `Drug name` (`<= $0.50` GPU) |
| **`ADR-007`** | Ergonomía humana y de agente (`import phenocel as pc`, `.h5ad`/DESeq2 + IDs `HGNC/Ensembl/UniProt/Entrez`, MCP v2 endurecido, *air-gapped* por defecto, `SKILL.md`/`Agent Plugins 1.0`, y **recetas `BioMCP` + `AlphaFold Kinome`**) | `v0.2.0` | Auditoría seguridad/tokens MCP `v0.1`, `SkillsBench` (`+51.9 pp`), `AlphaFold Kinome` (10 dic 2026) |
| **`ADR-008`** | Disciplina de 1 mantenedor: absorber `v0.1.1` en `v0.2.0`, mantener `app/` congelado (`frozen-v0.1`) en el repo, simplificar `html_export.py` (~500 LOC) e imponer CI + *biological sanity gates* | `v0.2.0` | Inventario `~78K` LOC (`app/` `12.5K` + `html_export.py` `4.8K`), fallos de cordura `v0.1` |

---

## `ADR-001` — Identidad *Experimental-First, Virtual-Cell-Extended* y Contrato de 3 Capas (`EvidenceTier`)

### Contexto y evidencia
- En `v0.1.0`, precomputar `2,763` fármacos clínicos conocidos usando un *virtual cell* (`google/cellgemma-e4b`, techo ~49%) produjo una paradoja de producto: sustituyó datos experimentales reales por aproximaciones sintéticas que dejaron los 5 tumores sólidos en azar (`AUROC=0.5053`, Melanoma devolviendo 4 corticoides tópicos) y fallaron pruebas básicas de cordura (`ABL1 -> #1 octinoxate`, `Erlotinib` vs `Gefitinib` anticorrelacionados en `#2,691/2,762`).
- Los resultados de *Virtual Cell Challenge 2026* (nov 2026) confirman el límite estructural del estado del arte: el ganador (Illumina BioInsight, entrenado sobre un *Billion Cell Atlas* cerrado) alcanza `0.440` sobre `1.0`.
- En paralelo, Gate E demostró que **atlas experimentales comerciales limpios** (`Tahoe-100M` `CC0-1.0`, `Replogle 2022` `CC-BY-4.0`) igualan o superan a `CellGemma` en CPU puro sin necesidad de `stage1_ranks.npz`, mientras Gates B y C confirmaron que `CellGemma` (`Apache-2.0`) **sí** aporta valor genuino en su nicho real (sensibilidad dosis-respuesta `1.912×` `p=1.82e-12`, especificidad `2×2` `RPE1/K562`, y simulaciones *on-demand* donde no hay experimento).

### Decisión
1. **Nueva identidad de PhenoCel:** *Motor estándar, ligero, local/privado, comercialmente limpio y agnóstico al modelo para cribado farmacotranscriptómico inverso* — **Experimental-First, Virtual-Cell-Extended**.
2. **Contrato de 3 niveles de evidencia (`EvidenceTier`) ya congelado en `schemas.py` de `v0.2.0`** para evitar rupturas de esquema en `v0.3`:
   - `experimental_direct` (**Capa 1**): evidencia experimental directa en atlas reales (`Tahoe-100M`, `Replogle`, `EmeraldBay`, `LINCS` importado localmente o packs BYO del usuario).
   - `statistical_transfer_cpu` (**Capa 2**): transferencia estadística en CPU a líneas/contextos no medidos (estilo `tahoebio/Rhaister`, `Apache-2.0`).
   - `virtual_cell_gpu` (**Capa 3**): modelos fundacionales generativos *on-demand* (`google/cellgemma-e4b` `Apache-2.0` como Plugin #1; modelos académicos opt-in) reservados a moléculas inéditas, dosis no medidas o combinaciones.
3. **Secuenciación pragmática para 1 mantenedor:**
   - **`v0.2.0`** entrega **Capa 1 completa** + **Capa 3 ya validada desacoplada tras protocolo agnóstico (`CellGemma`)**.
   - **`v0.3.0`** entrega **Capa 2 (`Rhaister` CPU)** únicamente tras superar su propio Gate empírico (**`V3-Gate-G`**, exigiendo mejora real frente al consenso pan-sólido de Capa 1, dado que en Gate E2 el consenso pan-sólido venció al órgano-específico de pocas líneas), junto al comparador multi-modelo (*Virtual Cell Reality Check*, `phenocel eval`) y combinatorias *wet-lab*.
4. **Regla innegociable de transparencia:** nunca mezclar silenciosamente `experimental_direct`, `statistical_transfer_cpu` y `virtual_cell_gpu` en un mismo ranking sin etiqueta explícita de `EvidenceTier` por pack y por candidato.

---

## `ADR-002` — Puntos Dulces Operativos (Retiro de Dogmas `v0.1`, Cero `duckdb` y Cero Vector DBs)

### Contexto y evidencia
- Las metas de `v0.1` (`<10 ms`, `<150 MB` RAM total, `2` contextos fijos) fueron útiles como disciplina de prototipo en 5 días, pero convertidas en dogma expulsan biología crítica (p. ej., reducir Tahoe a `cell_eval` 2k-HVG para pesar `3 MB` pierde el `78.15%` de genes CREEDS y `9/10` genes Szalai).
- Por otro lado, incorporar servidores de bases vectoriales (Qdrant/Milvus/Docker) o motores SQL pesados (`duckdb`) en el core rompería la portabilidad de 8 dependencias ligeras (`201 KB` wheel, instalación en `11.9 s`).

### Decisión
Regla filtro obligatoria para toda decisión técnica de `v0.2+`: **«¿Esto mejora de verdad las decisiones biológicas que puede tomar un científico o un agente —o solo mejora una métrica técnica/estética?»**

- **Velocidad vs. estadística:** **`<1 s`** en búsqueda estándar y **`2–10 s` en CPU** para consultas con rigor extendido (consenso entre 10+ líneas celulares, FDR empírico o espacio funcional). Priorizar siempre mayor señal biológica sobre bajar de `300 ms` a `10 ms`.
- **Memoria y almacenamiento:** **packs modulares por atlas/tejido (`100–600 MB` cada uno)** leídos de disco bajo demanda vía **`numpy.memmap` (`float16`/`float32`) + `pyarrow` Parquet**, operables en un portátil estándar de `16 GB` RAM y escalables a `100,000+` firmas sin servidor externo.
- **Core ligero mantenido:** cero `torch`, cero `transformers`, cero `duckdb`, cero Docker y cero bases vectoriales externas en el núcleo instalable (`pip install phenocel`).

---

## `ADR-003` — Estrategia de Datos (Profundidad + Amplitud) y **Regla de Tara (`not_measured` ≠ `0.0`)**

### Contexto y evidencia
- **Trampa del atajo `cell_eval` (Gate E):** `tahoe-de-rhaister/cell_eval` (`0.995 GB`, 2k HVGs) pierde el **`78.15%`** de los genes CREEDS sólidos, **`9/10`** genes Szalai, **`5/8`** genes Modo C y sufre una heteroscedasticidad extrema (`delta_mad` vs basal DMSO Spearman **`0.9830`**).
- **Brecha de amplitud de `Tahoe-100M`:** aunque `Tahoe-100M` (`CC0-1.0`) ofrece profundidad extraordinaria (`50` líneas × `3` dosis × genoma completo), solo cubre **`379` fármacos** (~15% del arsenal clínico). Depender únicamente de Tahoe dejaría al usuario ciego frente al 85% de los medicamentos aprobados.
- **Trampa del «cero silencioso» (contrato `Tara` + `V2-G1` Reviewer #2 WARN #2):** rellenar genes no cubiertos, fármacos no ensayados en un órgano, expresiones basales no disponibles o viabilidades no medidas con `0.0` confunde *«ausencia de medición»* con *«efecto biológico nulo medido»* (distorsionando medianas, normas $L_2$, denominadores de consenso y rankings Modo C).

### Decisión
1. **Arquitectura de datos complementaria (Profundidad + Amplitud + Privacidad):**
   - **Packs oficiales `commercial_safe` en Hugging Face Datasets (ETL CPU ejecutado una sola vez por PhenoCel → el usuario descarga `150–450 MB`, nunca `40–90 GB`):**
     - `tahoe_100m_full` (`CC0-1.0`, compilado desde `pdex`/`PyDESeq2` `log2FC` genoma completo `~19K` genes, multi-dosis `0.05/0.5/5.0 uM`, estadísticas por línea celular para consenso).
     - `replogle_k562` + `replogle_rpe1` (`CC-BY-4.0`, contexto tumoral y no tumoral, sanitizando y auditando las `253` entradas `+inf` en `ATF3`/`CCL2` de `rpe1`).
     - `emeraldbay` (`CC-BY-4.0`, 52 líneas × 91 tratamientos + combinaciones + viabilidad real a 5 días).
   - **Amplitud experimental local sin violar licencias:** `phenocel pack import lincs` compila en local desde GEO público (`GSE92742`/`GSE70138`) un pack v2 de `33K+` compuestos sin que PhenoCel redistribuya artefactos CLUE.
   - **Extensibilidad privada (`BYO`):** `phenocel pack build` compila tablas DE propias de cualquier laboratorio (compatibles de serie con el contrato DE sin umbral de **`ArcInstitute/cell-eval2`**) al formato Pack v2 en local.
2. **La Regla de Tara (invariante transversal obligatorio en Pack v2, Scoring, Esquemas y MCP):**
   - **Distinción estricta `not_measured` vs `0.0`:**
     - En almacenamiento (`layers/*.npy`, `basal_expr.npz`), los valores no medidos se codifican explícitamente como `NaN` junto a máscaras booleanas `measured_mask` (o sentinela explícito en columnas Parquet `null`), **nunca como `0.0`**.
     - En **scoring**, las sumas, productos internos, Z-scores y normas operan estrictamente sobre la **intersección medida** (`valid_mask = query_measured & candidate_measured`), registrando explícitamente `n_genes_measured` / `n_universe_covered` y devolviendo `MeasurementStatus = "not_measured"` cuando un gen, fármaco o capa falta.
     - En **consenso multi-línea**, se reportan por separado `n_lines_measured` (líneas en las que el fármaco/gen fue realmente ensayado) y `n_lines_supporting` (líneas con señal concordante significativa), sin contar jamás líneas no ensayadas como evidencia nula.
     - En **Modo C**, una diana ausente del pack o sin vector basal se reporta como `basal_status="not_measured"` (distinto de `basal_status="measured"` con `basal_mean_expr=0.0`, como `EGFR` en K562).
     - En **viabilidad**, un compuesto ausente de `EmeraldBay`/`DepMap PRISM` reporta `viability_status="not_measured"` (`value=None`), nunca `0.0`.
   - **Inventario explícito y cero sustitución silenciosa:** exponer `list_packs` (en SDK, CLI y MCP) con versiones, licencias y cobertura real; si el usuario solicita un pack, tejido, dosis o gen no presente, PhenoCel **nunca sustituye silenciosamente un dataset por otro** (p. ej. caer de un tejido a pan-sólido o de experimental a `CellGemma` sin consentimiento explícito).

---

## `ADR-004` — Política Estricta de Licencias en 3 Niveles (`commercial_safe` / `local_import_only` / `academic_nc`)

### Contexto y evidencia
- Gate E5 descubrió que `Broad Drug Repurposing Hub 20200324` arrastra términos `Non-Commercial / RUO` de CLUE y que `tahoebio/parse-de-rhaister` declara `cc-by-4.0` en HF pese a que `Parse 10M PBMC` *upstream* es **`CC-BY-NC-4.0`**.
- La investigación del ecosistema dic 2026 verificó que `ArcInstitute/STATE` tiene licencia dual restrictiva (trial 90d, sin servicio a terceros), `PIE`/`Stack`/`X-Atlas`/`DrugReflector`/`AlphaGenome 2`/`AlphaFold Kinome` son no comerciales (`CC-BY-NC`), y `ChEMBL` usa **`CC-BY-SA-3.0`** (Share-Alike: contagiaría el licenciamiento de metadatos derivados).

### Decisión
Todo pack y recurso de PhenoCel declara obligatoriamente `license_tier`, `upstream_license` y `attribution` en `manifest.json` y se documenta en **`THIRD_PARTY_LICENSES.md`**:

1. **`commercial_safe` (por defecto en toda instalación y descarga automática):** estrictamente `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0` o Dominio Público:
   - Atlas: `Tahoe-100M` (`CC0-1.0`), `Replogle 2022` (`CC-BY-4.0`), `EmeraldBay` (`CC-BY-4.0`), `CREEDS v1.0` (`CC-BY-4.0`, solo benchmarks).
   - Metadatos químicos/clínicos y viabilidad (reemplazando `Broad Hub` y evitando redistribuir dumps `ChEMBL` `CC-BY-SA`): **`Open Targets`** (`molecule`/`mechanismOfAction`/`indication`, `Apache-2.0`/`CC0` — verificando en `V2-S3` la procedencia *upstream* de campos derivados de ChEMBL antes de empaquetar en `THIRD_PARTY_LICENSES.md`) + **`Tahoe`** (`CC0-1.0`) + **`FDA Orange Book`** (Dominio Público EE. UU.) + **`DepMap/PRISM`** (`CC-BY-4.0` en `DepMap Public`, verificando en `V2-S3` la versión/licencia exacta frente a términos históricos de `PRISM`) + **`HGNC`** (`CC0`/DP).
   - Espacio funcional comercial: **`Reactome` (`CC0`), `WikiPathways` (`CC0`), `GO` (`CC-BY-4.0`), `MSigDB Hallmark` (`CC-BY-4.0`)**; las matrices `PROGENy`/`CollecTRI` solo entran en `commercial_safe` si se verifica un subconjunto 100% libre de recursos NC/SA (de lo contrario se empaquetan en `academic_nc`).
   - Modelos abiertos comerciales: `google/cellgemma-e4b` (`Apache-2.0`), `tahoebio/Rhaister` (`Apache-2.0`, `v0.3`), `ArcInstitute/cell-eval2` (`MIT`).
2. **`local_import_only`:** `LINCS L1000` (GEO `GSE92742`/`GSE70138`) compilado localmente por el usuario vía `phenocel pack import lincs`; PhenoCel nunca redistribuye bundles CLUE.
3. **`academic_nc` (estrictamente opt-in vía `--allow-non-commercial` / `allow_non_commercial=True`):** `Parse 10M PBMC`, `Broad Hub 20200324` (solo compatibilidad/legado), `STATE`, `PIE`, `DrugReflector`, `AlphaFold Kinome` (receta externa). Jamás contamina un pack etiquetado `commercial_safe`.

---

## `ADR-005` — Motor Estadístico `v0.2`, Espacio Funcional Offline, Viabilidad Real y Abstención (Validado por `V2-Gate-F`)

### Contexto y evidencia
- En `v0.1`, `stage1_xsum` descartaba magnitudes LFC/*t-stat* de la consulta; no había BH-FDR, consenso multi-línea ni colapso por *scaffold* (`MTOR` devolvía 4 rapálogos seguidos); Modo C premiaba compuestos inertes con `tau=+100` (Gate D1) y demostró que *mRNA knockdown* de un solo gen no sirve como proxy de inhibición enzimática TKI (`20` EGFR Broad Hub: `AUROC=0.5183`); y Szalai (`prolif_arrest_z > 3` = `0/2,763` NO-OP en `tahoe_solid`, Gate D2) perjudicaba oncología cuando se aplicaba como filtro duro.
- En Gate E2 (`K=225 ∩ LINCS`), `SigCom LINCS` aún superó en macro AUROC a Tahoe 2k-HVG (`0.6446` vs `0.5539`), por lo que la formulación matemática exacta sobre genoma completo debe validarse empíricamente antes de congelarse.
- `AlphaFold Kinome` demostró el valor decisivo de calibrar la confianza por consulta y abstenerse explícitamente cuando la señal no supera el piso de incertidumbre.

### Decisión
1. **Validar primero con `V2-Gate-F` (`$0` CPU en `V2-S0`):** antes de congelar pesos en `V2-S4`, medir sobre **Tahoe genoma completo (`pdex`/`PyDESeq2` `log2FC`)** frente a `CREEDS` y firmas RNA-seq modernas (`DrugReflector` Zenodo / `TCGA`/`CPTAC`) + `Replogle` Modo A la ganancia real de cada componente.
2. **Scoring cuantitativo continuo ponderado + consenso multi-línea + inferencia estadística:**
   - Preservar magnitudes cuantitativas de la query (`LFC` / `t-stat` / `-log10(padj)`) en `weighted_xsum` / `weighted_xcos` / Spearman sobre la intersección medida (Regla de Tara), manteniendo compatibilidad con listas discretas `up`/`down`.
   - Agregar entre líneas celulares mediante **consenso explícito** (`n_lines_measured`, `n_lines_supporting`, concordancia de signo, mediana/cuantil robusto entre líneas) en vez de promedios ciegos.
   - Calibrar $\tau$ empírico estrictamente intra-modalidad/intra-contexto (corrigiendo el fondo mixto de `k562_aligned`), añadir **BH-FDR empírico** y **colapso/agrupación opcional por *scaffold* Murcko/MoA** para evitar listas redundantes.
   - **No clonar `v-scores` neuronales de `DrugReflector` en `v0.2`** (no comercial y atado a 978 genes L1000, no generaliza a packs BYO arbitrarios); sí aprovechar sus firmas públicas Zenodo para benchmarking tras verificar licencia de evaluación.
3. **Espacio funcional 100% offline (`phenocel.functional`, ~200 LOC puro NumPy/SciPy):** implementar `ULM` (*Univariate Linear Model*) y `WMean` (*Weighted Mean*) sobre colecciones verificadas comercialmente limpias (`Reactome`, `WikiPathways`, `GO`, `Hallmark` + subconjunto comercial verificado de vías/TFs si procede) tanto para robustez *bulk ↔ single-cell* como para reemplazar las llamadas externas a Enrichr por defecto en `explain_match`.
4. **Viabilidad real + Szalai indicación-consciente:** incorporar fenotipos experimentales de viabilidad (`EmeraldBay` 5d growth + `DepMap/PRISM` `CC-BY-4.0`) separando selectividad por *driver* de pan-citotoxicidad; mantener Szalai como proxy desglosado (`acute_stress_z`, `prolif_arrest_z`, *fallback* cuando la viabilidad experimental es `not_measured`) con política explícita por indicación (`indication_context: "oncology" | "non_oncology" | "unspecified"`), nunca exclusión silenciosa en oncología.
5. **Modo C moderado y honesto (Gate D1):** aplicar $s_0 = \operatorname{mediana}(\text{RMS}_{\text{off}})$, suelo `delta_min = 0.05`, guarda de signo Stage 1↔2 (cuando exista Stage 1), basal `float16` embebido (`42–52 KB` `.npz`) con distinción `not_measured` vs `0.0`, y aviso obligatorio **«el *knockdown* transcripcional de un gen no equivale a inhibición enzimática (TKI)»**.
6. **Confianza calibrada por consulta + abstención explícita (`ConfidenceStatus`):** toda consulta emite `high | moderate | low | abstain` junto a razones estructuradas (`low_gene_overlap`, `low_dynamic_range`, `below_null_floor`, `target_unexpressed`, `target_not_measured`, `domain_weak_neuro_cardio`), impidiendo para siempre devolver `tau = ±100` sobre ruido o vacío.

---

## `ADR-006` — `google/cellgemma-e4b` como Plugin Capa 3 + Micro-Gate `V2-Gate-B3` (`COMPOUND_001`)

### Contexto y evidencia
- Gates 1–5 y Gates A–C validan que `google/cellgemma-e4b` (`Apache-2.0`) tiene utilidad probada para dosis-respuesta en sólidos (Gate C `PASS`, `PDS=0.928`), especificidad de contexto `RPE1/K562` (Gate B1 `PASS`) y composición dual-drug reproducible en el modelo (Gate B2b `PASS`, requiriendo aviso *wet-lab*).
- Sin embargo, en `v0.1` el protocolo `InferenceBackend` acopla toda la arquitectura a tokens `+GENE`/`-GENE` de Gemma 4 y **aún no se ha medido la ablación quitando `Drug name:` (`COMPOUND_001`) manteniendo el SMILES idéntico**.

### Decisión
1. Desacoplar `src/phenocel/inference/` tras un protocolo agnóstico **`PerturbationPredictor`** (`src/phenocel/predictors/`) que devuelve vectores continuos DE + metadatos + `EvidenceTier`, dejando `CellGemma` (`predictors/cellgemma/`) como **Plugin #1 `Apache-2.0` de Capa 3** (preservando intacto su contrato verbatim, `NumPyExpressionDecoder` `<1e-5` y `BNB_SKIP_MODULES`).
2. Ejecutar **`V2-Gate-B3` (`Drug name -> COMPOUND_001`, 50 fármacos × 2 ramas pareadas, `~$0.30–$0.35`, `--max-budget-usd 0.50` en Modal `1× L40S`)** en **`V2-S0`** (no posponer a `v0.3`) para verificar empíricamente cuánto lee `CellGemma` el SMILES anónimo antes de documentar alcances *zero-shot medchem* en `v0.2`.

---

## `ADR-007` — Ergonomía Bioinformática, MCP v2 Endurecido, *Air-Gapped*, `Agent Plugins 1.0` y **Receta `AlphaFold Kinome`**

### Contexto y evidencia
- Auditoría forense `v0.1` detectó defectos críticos en MCP: bomba de `250K–350K` tokens en `simulate_perturbation`, *path traversal* en `export_report`, `26×` duplicación de `ProvenanceBlock`, bloqueo del *event loop* `asyncio`, `explain_match` $O(M)$ sin Modo C, fuga silenciosa de listas de genes confidenciales a Enrichr por defecto, y ausencia de SDK ergonómico/ingesta `.h5ad`/DESeq2/traducción de IDs.
- El ecosistema de agentes BioAI a dic 2026 (`SkillsBench` `+51.9 pp`, `anthropics/life-sciences`, `google-deepmind/science-skills`, `Agent Plugins 1.0`, `BioMCP`) favorece CLI deterministas + `SKILL.md` curada + MCP fino y sobrio.
- `AlphaFold Kinome` (Google DeepMind, 10 dic 2026, `CC BY-NC 4.0`, API REST `alphafold.ebi.ac.uk`, 372 Ser/Thr quinasas × 211,888 fosfositios humanos, **0 tirosina quinasas**) es un complemento directo de alto valor en flujos multi-herramienta (aguas arriba desde fosfoproteómica `CPTAC`, y aguas abajo para sugerir fosfositios biomarcadores de *target engagement*), siempre que PhenoCel exponga **`UniProt`** junto a `HGNC`/`Ensembl`/`Entrez` y documente la receta con sus guardrails.

### Decisión
1. **SDK Python y E/S bioinformática real:** API de primer nivel `import phenocel as pc` (`pc.search`, `pc.reverse`, `pc.target`, `pc.explain`, `pc.list_packs`, `pc.build_pack`, `.to_dataframe()`), lectura nativa de `.csv`/`.tsv` (`DESeq2`, `edgeR`, `limma`, `scanpy.tl.rank_genes_groups`, `cell-eval2`) y `.h5ad` vía `h5py` *lazy* (sin exigir `scanpy`/`anndata` en core), más puente offline **`phenocel.ids`** (`HGNC` + alias históricos + `Ensembl` + **`UniProt`** + `Entrez`).
2. **Privacidad *air-gapped* por defecto:** `enrichment_provider="offline"` (motor funcional local `phenocel.functional`) por defecto en CLI, SDK y MCP; cero tráfico HTTPS saliente hacia Enrichr/g:Profiler/Europe PMC salvo activación explícita del usuario.
3. **MCP v2 endurecido (`phenocel-mcp`):**
   - Añadir **`list_packs`** (contrato Tara) junto a las 6 herramientas core.
   - `simulate_perturbation` devuelve resumen compacto + **`artifact_id` handle** en caché acotada (eliminando los `300K` tokens).
   - `export_report` acepta `artifact_id` y escribe estrictamente dentro de un directorio *sandbox* (`PHENOCEL_REPORT_DIR`, rechazando `..` y rutas absolutas externas).
   - `ProvenanceBlock` solo en la raíz de la respuesta (eliminando `26×` duplicación).
   - Toda operación bloqueante envuelta en `asyncio.to_thread(...)`; `PackStore` con caché LRU acotada; `explain_match` en **$O(1)$** cubriendo **Modos A, B y C**.
4. **Distribución agéntica moderna (`Agent Plugins 1.0` + `SKILL.md`):** empaquetar `skills/phenocel/` (`SKILL.md`, `DECLARED-USE-CASE.md`, `backtests.md`, `references/honest-limits.md`, `references/thresholds.md`, `references/alphafold-kinome-recipe.md`, `sample/ground-truth.yaml`) + `.mcp.json`.
5. **Receta oficial de encadenamiento `AlphaFold Kinome` ↔ `PhenoCel` ↔ `BioMCP`:**
   - **Habilitador nativo en producto:** incluir `uniprot_ids` (además de `ensembl_id` y `entrez_id`) en `gene_metadata.parquet` y en las salidas de candidatos/dianas de PhenoCel.
   - **Flujo bidireccional documentado en `FUNCTIONAL_SPEC.md`, recursos MCP (`phenocel://docs/agent-recipes`) y `SKILL.md`:**
     - *Aguas arriba (`CPTAC` + AFK → PhenoCel):* fosfoproteómica + `AlphaFold Kinome` identifican una **Ser/Thr quinasa** hiperactiva (`UniProt` / `HGNC`) → PhenoCel busca inhibidores que fenocopien su *knockdown* o reviertan el programa transcripcional.
     - *Aguas abajo (PhenoCel → AFK → BioMCP):* PhenoCel prioriza inhibidores de una **Ser/Thr quinasa** (`MTOR`, `AURKB`, `PLK1`, `CDK4/6`, `AKT1`, etc.) → el agente pasa su `UniProt` a `AlphaFold Kinome` para proponer **fosfositios biomarcadores de *target engagement*** *wet-lab* → y encadena a `BioMCP` para ensayos clínicos y seguridad.
   - **Doble guardrail obligatorio:** (a) **cobertura estrictamente Ser/Thr** (`0` tirosina quinasas → excluir explícitamente `EGFR`, `ABL1`, `ALK`, `VEGFR`, `JAK`, `MET`, `BTK`); (b) **frontera legal `CC BY-NC 4.0`** (integración exclusivamente por encadenamiento externo opt-in; **nunca** redistribuir datos de AFK dentro de PhenoCel ni en packs `commercial_safe`).

---

## `ADR-008` — Poda de Superficie, Congelación de `app/` y *Biological Sanity Gates* en CI

### Contexto y evidencia
- Un único mantenedor no puede sostener con excelencia `~78K` LOC donde `app/` (`12.5K` LOC React/Three.js/FastAPI) y `html_export.py` (`4,763` LOC sin plantillas) representan el `22%` del repositorio sin mejorar decisiones biológicas.
- `v0.1` superó 352 tests técnicos sin CI automatizado y sin detectar fallos biológicos graves (`ABL1 -> octinoxate`, `GPNMB -> capecitabine tau=100`).

### Decisión
1. **Absorber `v0.1.1` en `v0.2.0`:** mantener `v0.1.0` congelado como *baseline* publicado (solo emitir un hotfix mínimo en `export_report` si se reportara el *path traversal* antes del lanzamiento de `v0.2.0`).
2. **Congelar `app/` en el repositorio (`frozen-v0.1`):** mantener `app/` dentro del repo sin modificarlo durante `v0.2`, explícitamente excluido del alcance `v0.2` y del nuevo CI, con el Hugging Face Space fijado en `phenocel==0.1.0`. Su extracción a un repositorio hermano o retiro definitivo se decidirá en el cierre de `v0.2.0` (`V2-S8`).
3. **Simplificar `html_export.py` en `V2-S6`:** reemplazar el monolito de `4,763` líneas por un generador modular autocontenido de `~500` LOC enfocado en legibilidad científica (`EvidenceTier`, `LicenseTier`, `ConfidenceStatus`/`Abstain`, `not_measured`, consenso multi-línea, vías offline, viabilidad/Szalai, enlaces STRING/OpenTargets, RUO).
4. **CI en GitHub Actions + *Biological Sanity Gates* desde `V2-S1`/`V2-S4`:** todo PR/push ejecuta `pytest`, `ruff`, `mypy --strict`, build Zero-PyTorch y una batería determinista de *sanity gates* biológicos sobre fixtures/packs reales que falla el build si reaparecen regresiones como `GPNMB:up -> tau=100` sobre ruido, confusión `not_measured == 0.0`, o fuga de datos `NC` en `commercial_safe`.
