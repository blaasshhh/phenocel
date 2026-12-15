# PhenoCel — Plan de Desarrollo, Puertas Empíricas y Roadmap (`v0.2`–`v1.0`)

> **Ámbito de este documento:** Define el **CUÁNDO**, el **ORDEN DE EJECUCIÓN ATÓMICO (`V2-S0`–`V2-S8`)**, las **PUERTAS DE DECISIÓN EMPÍRICA (`V2-Gate-B3`, `V2-Gate-F`, `V2-Gate-H`, `V3-Gate-G`)**, los **criterios de cierre (DoD)** y el **horizonte `v0.3.0`–`v1.0`** de **PhenoCel** (licencia Apache 2.0). *(El plan original de `v0.1` se conserva en [`docs/archive/DEVELOPMENT_PLAN_v0.1.md`](./archive/DEVELOPMENT_PLAN_v0.1.md).)*
>
> **Referencias cruzadas (regla de cero solapamiento):**
> - ADRs de redirección `v0.2` (`ADR-001`–`ADR-008`) → [`DESIGN_DECISIONS_v0.2.md`](./DESIGN_DECISIONS_v0.2.md)
> - Requisitos de producto, modos A/B/C, recetas `BioMCP` + `AlphaFold Kinome` → [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md)
> - Matemática de scoring, Regla de Tara, espacio funcional y validación 2026 → [`SCIENTIFIC_METHODOLOGY.md`](./SCIENTIFIC_METHODOLOGY.md)
> - Formato Pack `v2`, DAG de módulos, esquemas Pydantic y MCP endurecido → [`ARCHITECTURE.md`](./ARCHITECTURE.md)
> - Estado en vivo y números exactos de Gates cerrados (`1–6` y `A–E`) → [`SESSION_LOG.md`](./SESSION_LOG.md)

---

## 1. Filosofía de Ejecución (`v0.2`): *Empirical-First, Solo-Maintainer Sustainable*

La transición a `v0.2` (*Experimental-First, Virtual-Cell-Extended*) absorbe los arreglos de `v0.1.1` (`ADR-008`), mantiene congelado `app/` (`frozen-v0.1`) y concentra el esfuerzo de un solo mantenedor en **9 sesiones atómicas (`V2-S0`–`V2-S8`)** con coste GPU total inferior a **`$0.50`** (el grueso del trabajo corre en CPU local `$0`).

### Invariantes cerrados (`V2-D0`) vs. Decisiones abiertas por Gate

- **Cerrados (`ADR-001`–`ADR-008`):** giro *Experimental-First* con 3 `EvidenceTier` (`v0.2` = Capa 1 + Capa 3 `CellGemma` desacoplado; `v0.3` = Capa 2 `Rhaister` CPU), puntos dulces operativos (`<1 s` / `2–10 s` CPU, packs `100–600 MB` `mmap`/Parquet sin `duckdb`/Vector DBs), **Regla de Tara (`not_measured != 0.0`, `list_packs`, cero sustitución silenciosa)**, 3 niveles de licencia (`commercial_safe` / `local_import_only` / `academic_nc`), privacidad *air-gapped* por defecto, MCP v2 endurecido (handles + sandbox + `asyncio.to_thread` + $O(1)$ `explain_match`), `SKILL.md`/`Agent Plugins 1.0`, receta `AlphaFold Kinome` (`UniProt`, Ser/Thr-only, `CC BY-NC` externa), CI + *biological sanity gates* y simplificación de `html_export.py` (~500 LOC).
- **Abiertos hasta medir empíricamente:** (1) dependencia de `CellGemma` sobre `Drug name` vs SMILES anónimo (`V2-Gate-B3`); (2) parametrización exacta de scoring cuantitativo, consenso multi-línea, espacio funcional offline y viabilidad sobre Tahoe genoma completo (`V2-Gate-F`); (3) auditoría integral pre-release `v0.2.0` (`V2-Gate-H`); y (4) valor real de Capa 2 `Rhaister` CPU sobre el consenso pan-sólido de Capa 1 (`V3-Gate-G` en `v0.3`).

---

## 2. Puertas de Decisión Empírica (`v0.2` / `v0.3`)

| Gate | Sesión | Entorno / Coste | Pregunta abierta y criterio objetivo de cierre |
| :--- | :---: | :---: | :--- |
| **`V2-Gate-B3`** *(Ablación `Drug name` → `COMPOUND_001`)* | **`V2-S0`** | Modal `1× L40S` **`~$0.30–$0.35`** (`--max-budget-usd 0.50`, ~9–10 min) | Evaluar `50` fármacos (`25` oncología intracelular + `25` resto) en corrida pareada (`2` ramas: nombrada vs `COMPOUND_001` × `n_repeats=3` = `300` completaciones en `vllm==0.34.0`, o `150` completaciones / `<$0.20` si se reutiliza la rama nombrada bajo semilla/motor idénticos) con SMILES canónico idéntico bajo simetría `i != j` (`PDS`, `DES`/$\Delta$-Spearman, `Top-50 RBO_0.9` vs piso intra-drug `i != j`). **Criterio:** si retiene `>=80%` del techo `i != j`, documentar capacidad estructural genuina en SMILES anónimos; si cae por debajo, exigir advertencia explícita de sensibilidad al nombre químico en `domain_status="zero_shot_OOD"` y prohibir promesas de *zero-shot medchem* ciego. |
| **`V2-Gate-F`** *(Tahoe genoma completo + consenso + funcional offline + viabilidad)* | **`V2-S0`** | CPU local **`$0`** | Comparar `Tahoe-100M` genoma completo (`pdex` vs `PyDESeq2` `log2FC`, `93.95%` CREEDS) frente a `cell_eval` 2k-HVG (`21.85%` CREEDS) y `SigCom LINCS` en: (a) 7 cohortes `CREEDS` + firmas RNA-seq modernas (`DrugReflector` Zenodo `10.5281/zenodo.16921905` / `TCGA`/`CPTAC`); (b) scoring cuantitativo ponderado + consenso multi-línea vs `XSum` binario; (c) espacio funcional offline puro NumPy (`ULM`/`WMean` sobre `Reactome`/`WikiPathways`/`GO`/`Hallmark` + auditoría legal `PROGENy`/`CollecTRI`); (d) calibración de viabilidad real (`EmeraldBay` 5d + `DepMap PRISM`) frente a Szalai; y (e) Modo A `Replogle K562/RPE1` ↔ `Tahoe` (`col_then_row_zscore` vs `log2FC`, cerrando WARN #1 de `V2-G1`). Congela la receta ETL y el scoring de `V2-S3`/`V2-S4`. |
| **`V2-Gate-H`** *(Release Gate `v0.2.0`)* | **`V2-S8`** | CPU local **`$0`** | Auditoría `scientific-release-gate` completa: `benchmarks/results_v0.2.json` 1:1 en `README.md`/`BENCHMARKS.md`, pureza `commercial_safe` + `THIRD_PARTY_LICENSES.md`, Regla de Tara (`not_measured != 0.0`), presupuesto de tokens MCP y rechazo de *path traversal*, privacidad *air-gapped* por defecto, backtests de `SKILL.md` / `Agent Plugins 1.0`, CI *biological sanity gates* en verde, instalación limpia de wheel Zero-PyTorch (`<60 s`, `0` `torch`/`duckdb`/`scanpy`), y packs `v0.2` con SHA-256 en HF Datasets. |
| **`V3-Gate-G`** *(Capa 2 `Rhaister` CPU)* | **`V3-S1`** (`v0.3`) | CPU local **`$0`** | Evaluar `tahoebio/Rhaister` (`Apache-2.0`, ALS/Ridge + `Rhaister-O`) en líneas *held-out* frente al consenso pan-sólido de Capa 1 (que venció a órgano-específico en Gate E2). Solo promueve `EvidenceTier="statistical_transfer_cpu"` a producción si supera el consenso directo en líneas *held-out* sin romper calibración. |

---

## 3. Mapa de Sesiones Atómicas — Ciclo `v0.2.0` (`V2-S0`–`V2-S8`)

Una sesión atómica por hilo (30–120 min), siempre bajo contrato **Plan-First**, propiedad exclusiva de especialistas y auditoría independiente de **`phenocel-scientific-reviewer`**.

| Sesión | Objetivo único | Entorno | Especialistas asignados | Handoff / Cierre |
| :---: | :--- | :---: | :--- | :--- |
| **`V2-S0`** | **Pre-Flight Empírico:** `V2-Gate-B3` (`Drug name -> COMPOUND_001`, `<= $0.50`) + `V2-Gate-F` (Tahoe genoma completo `pdex`/`PyDESeq2` `log2FC`, consenso multi-línea, scoring cuantitativo, espacio funcional offline `ULM`/`WMean` + auditoría legal vías, viabilidad `EmeraldBay`/`PRISM`, Modo A `Replogle`) | Modal (`<= $0.50`) + CPU (`$0`) | `phenocel-inference-gpu` + `phenocel-bio-math` → `phenocel-scientific-reviewer` | **Gates `V2-Gate-B3` y `V2-Gate-F` `CLOSED`** en `benchmarks/v2_gate_b3.json`, `benchmarks/v2_gate_f.json` y `SESSION_LOG.md` |
| **`V2-S1`** | **Cimientos `v0.2`, IDs Offline, I/O Bioinformático y CI:** `schemas.py` v2 (`EvidenceTier`, `LicenseTier`, `ConfidenceStatus`, `MeasurementStatus` Tara, root-only `ProvenanceBlock`, `ArtifactHandle`), `phenocel.ids` (`HGNC`/alias/`Ensembl`/`UniProt`/`Entrez`/`kinase_family`), `phenocel.io` (`DESeq2`/`edgeR`/`limma`/`scanpy`/`cell-eval2` + *lazy* `h5py` `.h5ad`), y scaffold `.github/workflows/ci.yml` | CPU local | `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | Esquemas v2 + IDs + I/O + CI base en verde (`mypy --strict`, Zero-PyTorch) |
| **`V2-S2`** | **Motor `Pack v2`, `PackBuilder` estructural, `lincs_importer` y compatibilidad `v0.1`:** `phenocel.packs` (`PackRegistry` dinámico `commercial_safe`-first, `PackStore` `mmap` + LRU acotado + `list_packs` + cero sustitución silenciosa + `NaN`/máscara Tara, `PackBuilder` escritor estructural aceptando tablas normalizadas + hooks inyectables para capas derivadas sin violar DAG `packs -> {schemas, ids}`, `phenocel pack import lincs` desde GEO, adaptador lectura `v0.1`) | CPU local | `phenocel-bio-math` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | Suite `Pack v2` + Tara `not_measured != 0.0` + escritor `PackBuilder` (con hooks) + `import lincs` verificados |
| **`V2-S3`** | **ETL Atlas Comerciales Genoma Completo y `THIRD_PARTY_LICENSES.md`:** compilar una vez en CPU los packs `v0.2` (`tahoe_100m_full` genoma completo multi-dosis + consenso por línea, `replogle_k562`, `replogle_rpe1` sanitizando `+inf` → `not_measured`, `emeraldbay` + viabilidad 5d), metadatos limpios (`Open Targets` + `Tahoe` + `FDA Orange Book` + `DepMap PRISM`, auditando licencias *upstream* de `Open Targets` frente a registros ChEMBL y términos exactos de `DepMap Public` vs `PRISM`, cero `Broad Hub`/`Parse`/`ChEMBL SA`) y `THIRD_PARTY_LICENSES.md` | CPU local (`$0`) | `phenocel-bio-math` → `phenocel-scientific-reviewer` | Packs `v0.2` verificados en `.cache/packs/v0.2/` (`100–600 MB`, SHA-256, 100% `commercial_safe`) |
| **`V2-S4`** | **Espacio Funcional Offline, Scoring Cuantitativo, Guardrails y *Sanity Gates* CI:** `phenocel.functional` (`ULM`/`WMean` puro NumPy + colecciones limpias), `phenocel.scoring` (`WXSum`/`WXCos`/Spearman enmascarado Tara, consenso multi-línea, $\tau$ mono-modalidad + BH-FDR, colapso *scaffold* Murcko/MoA, viabilidad real + Szalai desglosado indicación-consciente, Modo C moderado + basal `float16` + aviso mRNA≠TKI, `QueryConfidence` + `Abstain / Low Signal`), implementación concreta de los hooks de `PackBuilder` (`szalai_hook`, `null_builder_hook`, `pathway_activity_hook`), y `tests/sanity/` conectado al CI | CPU local | `phenocel-bio-math` → `phenocel-scientific-reviewer` | Scoring v2 `<1 s`/`2–10 s` + hooks `PackBuilder` + *biological sanity gates* activos en GitHub Actions |
| **`V2-S5`** | **Desacoplamiento Capa 3 (`PerturbationPredictor` + Plugin `CellGemma`):** migrar `src/phenocel/inference/` a `src/phenocel/predictors/` tras protocolo agnóstico, preservar 100% contrato `CellGemma` (prompt verbatim, Stage 2 NumPy `<1e-5`, `BNB_SKIP_MODULES`, caché SQLite `DELETE`), aplicar reglas de `V2-Gate-B3` (`COMPOUND_001`) y etiquetado estricto `EvidenceTier="virtual_cell_gpu"` | CPU local | `phenocel-inference-gpu` → `phenocel-scientific-reviewer` | Plugin Capa 3 desacoplado + tests paridad/contrato en verde sin `torch` en core |
| **`V2-S6`** | **SDK Ergonómico, CLI `v2`, Enriquecimiento *Air-Gapped* y Reporte HTML Compacto:** `phenocel.sdk` (`import phenocel as pc`, `.to_dataframe()` *lazy*), `cli.py` v2 (`pack`, `search`, `reverse`, `target`, `explain`, `simulate`, `export-report`, `serve-mcp`, `--json`), `enrichment/` opt-in estricto (*air-gapped* por defecto), y reescritura modular de `reports/html_export.py` (~`500` LOC con badges `EvidenceTier`/`LicenseTier`/`not_measured`/`Abstain`/consenso/vías offline) | CPU local | `phenocel-mcp-platform` + `phenocel-viz-docs` → `phenocel-scientific-reviewer` | SDK + CLI + HTML ~500 LOC + test de 0 sockets salientes por defecto en verde |
| **`V2-S7`** | **MCP v2 Endurecido, `SKILL.md` y `Agent Plugins 1.0`:** `phenocel-mcp` v2 (`list_packs` + 6 tools, `artifact_id` handles en `simulate_perturbation`, *sandbox* estricto en `export_report`, `ProvenanceBlock` solo raíz, `asyncio.to_thread`, `explain_match` $O(1)$ Modos A/B/C), `skills/phenocel/` (`SKILL.md`, `DECLARED-USE-CASE.md`, `backtests.md`, `references/honest-limits.md`, `references/thresholds.md`, **`references/alphafold-kinome-recipe.md`** [Ser/Thr + `UniProt`, `CC BY-NC` externa], `sample/ground-truth.yaml`), `.mcp.json` y pruebas E2E `stdio` + `streamable-http` + receta `BioMCP` | CPU local | `phenocel-mcp-platform` + `phenocel-viz-docs` → `phenocel-scientific-reviewer` | MCP v2 endurecido + `Agent Plugins 1.0` + tests seguridad/tokens/E2E en verde |
| **`V2-S8`** | **Benchmarks Consolidados `v0.2`, Docs Públicos y Lanzamiento `v0.2.0`:** ejecutar suite completa `benchmarks/results_v0.2.json` (`CREEDS`, `DrugReflector` Zenodo / `TCGA`/`CPTAC`, `Replogle`, `EmeraldBay`, `V2-Gate-B3`), actualizar cara pública (`README.md`, `docs/BENCHMARKS.md`, `docs/MCP_AND_AGENTS.md`, `CHANGELOG.md`, `CITATION.cff`, `pyproject.toml`), cerrar **`V2-Gate-H`** (`scientific-release-gate`), publicar packs `v0.2` en HF Datasets, publicar `phenocel==0.2.0` en PyPI y decidir destino final de `app/` (`frozen-v0.1`) | CPU local (`$0`) | `phenocel-bio-math` + `phenocel-viz-docs` + `phenocel-mcp-platform` → `phenocel-scientific-reviewer` | **`V2-Gate-H` `CLOSED`**, HF Datasets `v0.2` + PyPI `phenocel==0.2.0` |

---

## 4. Definition of Done (DoD) Global para `v0.2.0`

`v0.2.0` solo se declara lista para publicación cuando se verifican simultáneamente todos estos criterios objetivos:

- [ ] **Gates cerrados:** `V2-Gate-B3`, `V2-Gate-F` y `V2-Gate-H` registrados en `docs/SESSION_LOG.md` con JSONs reproducibles (`--offline`, `0 NaN/Inf` inesperados, `0` rutas locales).
- [ ] **Cero regresiones de cordura biológica:** CI de GitHub Actions en verde incluyendo `pytest`, `ruff`, `mypy --strict`, wheel Zero-PyTorch y `tests/sanity/` (Regla de Tara `not_measured != 0.0`, abstención Modo C en `GPNMB:up`/`EGFR:down` K562, controles positivos reales, cero sockets HTTP salientes por defecto).
- [ ] **Pureza comercial y legal:** `100%` de packs descargados por defecto son `commercial_safe`, `THIRD_PARTY_LICENSES.md` cubre cada dataset/colección funcional, `LINCS` es `local_import_only`, `Parse`/`Broad Hub`/`STATE`/`AlphaFold Kinome` nunca contaminan el core comercial.
- [ ] **Seguridad y economía MCP:** `simulate_perturbation` devuelve handles compactos (`<= 4 KB`, adiós bomba 300K tokens); `export_report` bloquea *path traversal* mediante *sandbox* verificado en tests; `ProvenanceBlock` solo raíz; `explain_match` $O(1)$ en Modos A/B/C; `list_packs` y cero sustitución silenciosa verificados.
- [ ] **Empaquetado ligero:** `uv build` produce una wheel limpia instalada en `.venv` vacío sin GPU en `<60 s`, con `0` `torch`/`transformers`/`duckdb`/`scanpy`/`anndata`/`pandas` obligatorios y sin activos de `app/` (`frozen-v0.1`).
- [ ] **Sign-off final:** veredicto `APPROVE` (0 `BLOCK`) de `phenocel-scientific-reviewer` bajo `scientific-release-gate`.

---

## 5. Presupuesto y Matriz de Riesgos (`v0.2`)

### 5.1 Presupuesto Estimado `v0.2.0`
- **`V2-S0` (`V2-Gate-B3` `COMPOUND_001`):** `50` fármacos × `2` ramas pareadas (nombrada + `COMPOUND_001`) × `n_repeats=3` (`300` completaciones) en `1× NVIDIA L40S` (`vllm==0.34.0`) ≈ **`$0.30–$0.35`** brutos (~9–10 min, dentro del tope `--max-budget-usd 0.50`; `<$0.20` si se reutiliza la rama nombrada bajo condiciones idénticas).
- **`V2-S0` (`V2-Gate-F`) + `V2-S1`–`V2-S8` (ETL Tahoe genoma completo, Replogle, EmeraldBay, benchmarks, CI, release):** **`$0.00` GPU** (100% CPU local / almacenamiento temporal de staging en `.cache/`).

### 5.2 Matriz de Riesgos Técnicos y Mitigaciones

| Riesgo | Probabilidad | Impacto | Mitigación operativa |
| :--- | :---: | :---: | :--- |
| **Volumen de origen `Tahoe pdex`/`PyDESeq2` (`40–89 GB`) satura disco/RAM durante el ETL `V2-S0`/`V2-S3`** | Media | Alto | Procesamiento *streaming* particionado por placas/dosis/líneas con `pyarrow.dataset` hacia matrices `mmap` `float16` (`150–450 MB` finales); el usuario final nunca descarga los 40–89 GB. |
| **Tahoe genoma completo (`379` fármacos) sigue por debajo de `SigCom LINCS` en amplitud terapéutica** | Alta | Alto | Asumido por diseño (`ADR-003`): Tahoe aporta profundidad multi-dosis/multi-línea `CC0-1.0`, mientras **`phenocel pack import lincs`** ofrece `33K+` compuestos en 1 comando local y **`phenocel pack build`** habilita bibliotecas privadas. |
| **`V2-Gate-B3` revela fuerte dependencia de `CellGemma` en `Drug name` frente a SMILES anónimo** | Media | Medio | Medido al arranque en `V2-S0` por `<= $0.50`; si cae la fidelidad, se documenta honestamente en `honest-limits.md` y se acota la advertencia `zero_shot_OOD` sin sobreprometer *medchem* ciego. |
| **Contaminación `CC-BY-NC` o `CC-BY-SA` en matrices `PROGENy`/`CollecTRI` o metadatos químicos** | Media | Alto | Core comercial basado estrictamente en `Open Targets` + `Tahoe` + `FDA Orange Book` + `Reactome`/`WikiPathways`/`GO`/`Hallmark`; `PROGENy`/`CollecTRI` auditados por fuente antes de entrar en `commercial_safe` (si no están limpios, van a `academic_nc`). |
| **Deriva de mantenimiento en `app/` o `html_export.py` agotando al mantenedor único** | Media | Alto | `app/` congelado (`frozen-v0.1`) y excluido de `v0.2`/CI; `html_export.py` reducido de `4,763` a `~500` LOC modulares. |

---

## 6. Horizonte Post-`v0.2` (`v0.3.0` y `v0.4–v1.0`)

### `v0.3.0` — Capa 2 (`Rhaister` CPU), *Virtual Cell Reality Check* y Distribución Comunitaria
1. **Capa 2 (`statistical_transfer_cpu`):** evaluar **`tahoebio/Rhaister` (`Apache-2.0`)** mediante **`V3-Gate-G`** en líneas celulares *held-out*; si supera al consenso pan-sólido de Capa 1, integrar `src/phenocel/predictors/rhaister/` reutilizando el contrato `PerturbationPredictor` ya listo en `v0.2`.
2. ***Virtual Cell Reality Check* (`phenocel eval`):** evaluador estandarizado compatible con `ArcInstitute/cell-eval2` para auditar bajo las mismas reglas (Regla de Tara, PDS/DES/RBO, `CREEDS`/RNA-seq moderno) cualquier predictor enchufable (`CellGemma`, `Rhaister` y modelos académicos opt-in como `STATE`/`PIE` bajo `--allow-non-commercial`).
3. **Combinatorias *wet-lab*:** benchmark y soporte de búsqueda combinatoria contrastada contra **`EmeraldBay`** y **`Norman 2019`** (cerrando el hueco *wet-lab* de Gate B2b).
4. **Mejoras candidatas del motor de scoring (sujetas a Gate empírico en CPU antes de implementar, derivadas de `benchmarks/results_v0.2.json`):**
   - **Agregación consciente de la curva dosis-respuesta (`0.05 / 0.5 / 5.0 uM`):** puntuar compuestos aprovechando la coherencia entre dosis (evitando la caída por estrés a `5.0 uM` en inhibidores potentes sin perder compuestos débiles que solo responden a `5.0 uM`).
   - **Capa precalculada de reguladores TF cero-taint (`CC-BY-4.0`) + fusión calibrada multi-espacio:** combinar de forma calibrada señal a nivel de genes, vías (`Hallmark+PROGENy`) y regulones TF (especialmente para consultas *cross-platform* como microarrays ↔ scRNA-seq).
   - **Consenso multi-línea con ponderación suave por linaje/expresión basal + híbrido genoma completo:** dar mayor peso *empirical-Bayes* a líneas que expresan la diana/contexto sin perder la estabilidad pan-sólida, y combinar la resolución por línea (`G_sub`) con el vector pan-genoma completo (`25K` genes).
   - **Búsqueda federada multi-pack:** consultar simultáneamente varios packs locales (`tahoe_100m_full` + `LINCS` local + packs BYO) manteniendo calibración, `EvidenceTier` y `LicenseTier` estrictamente separados y auditables por origen.
5. **Distribución en hubs BioAI y publicación académica:** PRs oficiales de `skills/phenocel/` a **`K-Dense-AI/claude-scientific-skills`** y **`mims-harvard/ToolUniverse`** (cubriendo el vacío verificado en conectividad inversa), y envío del manuscrito metodológico a **JOSS / bioRxiv**.

### `v0.4`–`v1.0` — Multimodalidad y Registro Comunitario de Packs
- Capas opcionales adicionales en Pack v2 sin romper el esquema (`morphology` / `JUMP-CP` Cell Painting, proteómica cuantitativa), plugins causales/GNN opt-in (`PDGrapher`, `MIT`), y catálogo comunitario federado de recetas `phenocel pack build` auditadas por licencia.
