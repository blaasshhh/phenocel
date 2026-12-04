# PhenoCel — Especificación Funcional (PRD)

> **Documento:** Especificación Funcional de Producto (`WHAT` & `WHY`)  
> **Versión objetivo:** `v0.1` (Open-Source, Licencia Apache 2.0)  
> **Modelo base:** `google/cellgemma-e4b` (Apache 2.0)  
> **Documentos relacionados:** [SCIENTIFIC_METHODOLOGY.md](./SCIENTIFIC_METHODOLOGY.md) (algoritmos, métricas y calibración) · [ARCHITECTURE.md](./ARCHITECTURE.md) (diseño técnico, módulos y artefactos) · [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) (hoja de ruta y validación empírica)

---

## 1. Visión, Propósito y Posicionamiento

### 1.1 Qué es PhenoCel

**PhenoCel** es un motor abierto (*open-source*, Apache 2.0) de **cribado farmacotranscriptómico inverso** y simulación de perturbaciones celulares construido sobre `google/cellgemma-e4b`, diseñado bajo el principio **Zero-GPU First**.

Mientras que los modelos fundacionales celulares predicen *hacia adelante* cómo cambia el transcriptoma de una célula ante una perturbación concreta (*perturbación → perfil transcripcional*), la investigación biomédica y el descubrimiento de fármacos requieren responder habitualmente a la pregunta *inversa*: **dado un gen, una firma patológica o una diana terapéutica, qué moléculas reproducen, revierten o modulan ese estado celular con rigor estadístico y seguridad biológica.**

PhenoCel convierte las predicciones de `google/cellgemma-e4b` en una herramienta práctica, auditable y componible accesible desde Python, línea de comandos (CLI), servidores MCP (*Model Context Protocol*) y salidas visuales ligeras.

### 1.2 El problema que resuelve

El ecosistema actual presenta tres barreras críticas que impiden aprovechar `google/cellgemma-e4b` en flujos reales de bioinformática y agentes científicos:

1. **CellGemma no es un modelo conversacional ni consultable inversamente:**  
   `google/cellgemma-e4b` es un modelo causal altamente especializado que exige una plantilla de entrada rígida (preámbulo exacto sin modo *chat* ni *system prompt*, lista ordenada de los 1.000 genes basales de control, predicción media global y perturbaciones codificadas con `SMILES` o descripciones de `kg_sentences.json`) y emite un flujo residual ordenado de genes (`+GENE` / `-GENE`) que posteriormente debe decodificarse con un `ExpressionDecoder` específico por *dataset*. No es posible preguntarle directamente en lenguaje natural qué fármaco revierte una enfermedad ni realizar búsquedas inversas sobre miles de perturbaciones.
2. **Barrera de GPU y fricción de infraestructura:**  
   Los pesos de `google/cellgemma-e4b` ocupan ~15,46 GB en `bfloat16`, y ejecutar cribados masivos de miles de compuestos y genes requiere GPUs de centro de datos (e.g., L40S/A100). Exigir a cada investigador o agente instalar PyTorch (~2 GB), descargar modelos de 15 GB, levantar contenedores Docker o administrar bases de datos vectoriales bloquea la adopción inmediata. PhenoCel elimina esta barrera precalculando índices científicos compactos (~80–150 MB en RAM) distribuibles vía Hugging Face Datasets, que permiten puntuar todo el catálogo en **menos de 10 ms en CPU** (sin GPU, sin Docker y sin bases vectoriales), reservando el cómputo GPU (local o serverless en Modal) exclusivamente para simulaciones *on-demand* de perturbaciones fuera del catálogo.
3. **Falta de rigor farmacotranscriptómico en búsquedas ingenuas:**  
   Comparar perturbaciones mediante similitud de coseno ingenua sobre el transcriptoma completo o cruzar perfiles de linajes celulares incompatibles (por ejemplo, *knockdown* CRISPRi en leucemia mieloide K562 frente a perfiles farmacológicos exclusivos de tumor sólido donde marcadores clave como `EGFR` tienen expresión basal cero) genera falsos positivos severos. Además, sin calibración empírica ni control de toxicidad, los resultados se ven dominados por compuestos promiscuos y firmas genéricas de muerte celular. PhenoCel integra de fábrica alineamiento de linaje celular, calibración empírica tipo $\tau$-score y alertas automáticas de promiscuidad y citotoxicidad.

### 1.3 Posicionamiento composable en el ecosistema BioAI

PhenoCel sigue una filosofía de **especialización quirúrgica y alta componibilidad**:

- **Lo que PhenoCel SÍ posee:** simulación controlada de perturbaciones con CellGemma, indexación alineada por linaje, búsqueda inversa calibrada en los 3 modos core (fenocopias, reversión de enfermedad y modulación de diana), explicación biológica directa del emparejamiento (genes *leading-edge*, enriquecimiento funcional ligero sin API keys vía `Enrichr` / `g:Profiler`, referencias rápidas en `Europe PMC` y metadatos locales del Broad Drug Repurposing Hub) y exportación de reportes reproducibles.
- **Lo que PhenoCel NO reinventa:** no duplica *gateways* exhaustivos de literatura biomédica, ensayos clínicos, farmacovigilancia o variantes genómicas ya resueltos por **BioMCP**, ni pretende sustituir plataformas multi-herramienta orquestadoras como **Biomni** o **ToolUniverse**.
- **Sinergia natural:** `phenocel-mcp` está diseñado para convivir lado a lado con **BioMCP** y registrarse como proveedor especializado dentro de **Biomni / ToolUniverse**, aportando la capa de *conectividad transcriptómica y simulación de célula virtual* que complementa la evidencia clínica y bibliográfica.

---

## 2. Perfiles de Usuario (Personas) y Flujos de Valor

| Persona | Contexto y necesidad principal | Superficie principal | Flujo de valor con PhenoCel |
| :--- | :--- | :--- | :--- |
| **1. Bioinformático / Científico Computacional** *(Lab farma o academia)* | Dispone de firmas RNA-seq de enfermedad, *hits* de cribados CRISPR o dianas terapéuticas y necesita priorizar compuestos con métricas calibradas y trazables para discutir con biólogos experimentales. | Biblioteca Python (`phenocel`), CLI y Reporte HTML | Carga su firma en portátil (sin GPU), ejecuta `reverse`, `search` o `target` en milisegundos, filtra alertas de promiscuidad/estrés y genera un reporte HTML autocontenido con trazabilidad completa (`Provenance`) para el equipo de laboratorio húmedo. |
| **2. Desarrollador / Investigador BioAI** *(Agentes científicos y pipelines)* | Construye agentes autónomos (Claude Desktop, Cursor, flujos con BioMCP o Biomni/ToolUniverse) que necesitan simular perturbaciones o buscar fármacos de forma determinista y estructurada. | Servidor MCP (`phenocel-mcp`) y SDK Python | Conecta `phenocel-mcp` (`stdio` o `streamable-http`), encadena búsquedas inversas con consultas de ensayos clínicos/literatura en BioMCP y consume respuestas JSON tipadas con procedencia verificable, sin operar infraestructura GPU. |
| **3. Usuario Explorador Zero-GPU** *(Biólogo experimental, estudiante o evaluador)* | Quiere comprobar rápidamente si existe un fármaco que fenocopie un gen de interés, revierta una lista corta de genes o module una diana (e.g., antígeno CAR-T) sin escribir código ni configurar GPUs. | Mini-demo web (HF Space) y CLI básica | Accede al espacio interactivo en navegador (CPU) o ejecuta un comando CLI único, explora los 3 modos en segundos y revisa explicaciones biológicas claras acompañadas de advertencias científicas explícitas. |

---

## 3. Los 3 Modos de Cribado Core (Requisitos Funcionales)

PhenoCel estructura su propuesta funcional alrededor de **tres modos de cribado inverso** y una capacidad transversal de **simulación directa** (*forward*) para perturbaciones fuera de catálogo. Las formulaciones matemáticas detalladas, el emparejamiento en espacio dual (Stage 1 ranqueado y Stage 2 continuo) y los algoritmos de calibración se especifican en [SCIENTIFIC_METHODOLOGY.md](./SCIENTIFIC_METHODOLOGY.md).

### 3.1 Modo A — Descubrimiento de Fenocopias (`CRISPR → Fármaco`, $\tau > 0$)

- **Objetivo funcional:** Dado un gen objetivo perturbado mediante *knockdown* CRISPRi, identificar moléculas pequeñas cuyo perfil transcripcional inducido imite (*fenocopie*) el efecto del silenciamiento genético.
- **Requisito de alineamiento de linaje (crítico):** Las comparaciones entre CRISPRi y fármacos deben ejecutarse en el contexto alineado **`k562_aligned`**, donde tanto la perturbación genética (decodificador `k562`) como la respuesta farmacológica (las mismas células control `k562` renormalizadas al dominio de `tahoe` sobre los 18.127 genes compartidos) comparten exactamente el mismo estado celular basal. El sistema **nunca** debe cruzar ingenuamente perfiles CRISPRi de K562 contra un catálogo exclusivamente de tumor sólido.
- **Entradas:**
  - Símbolo HGNC del gen a fenocopiar (validado contra la intersección de vocabulario y `kg_sentences.json`) o una firma CRISPR precalculada/simulada.
  - Parámetros opcionales: `top_k`, filtro por fase clínica (e.g., fármacos aprobados `Launched` o `Phase 3` del Broad Drug Repurposing Hub), umbral máximo de promiscuidad y filtro de estrés/citotoxicidad.
- **Salidas requeridas:**
  - Lista ordenada de compuestos con **conectividad positiva calibrada ($\tau > 0$)**, donde valores más altos indican mayor similitud fenotípica tras calibrar contra la distribución empírica del catálogo.
  - Genes *leading-edge* concordantes (regulados al alza o a la baja en la misma dirección en CRISPRi y fármaco).
  - Metadatos farmacológicos (nombre, SMILES canónico, mecanismo de acción conocido `MoA`, fase clínica, concentración evaluada).
  - Indicadores de `promiscuity_score`, `viability_stress_score`, alertas automáticas y bloque `Provenance` completo.
- **Criterio de validación funcional:** Capacidad de recuperar ejes biológicos conocidos en K562 (e.g., perturbaciones en `BCR/ABL1`, `HDAC1`, `MTOR` o `MYC` emparejadas con sus inhibidores de referencia).

### 3.2 Modo B — Reversión de Firma Patológica (`Enfermedad → Fármaco`, $\tau < 0$)

- **Objetivo funcional:** Dada una firma transcriptómica externa asociada a una enfermedad o fenotipo indeseado, identificar moléculas capaces de inducir una respuesta transcripcional opuesta que tienda a revertir dicha firma.
- **Contexto celular:** Por defecto **`tahoe_solid`** (células basales de tumor sólido de `tahoe`), con posibilidad explícita de consultar también **`k562_aligned`** para patologías hematológicas/mieloides o para comprobar consistencia entre linajes.
- **Entradas aceptadas:**
  1. **Modo lista de genes:** listas `up_genes` y `down_genes` en nomenclatura HGNC (sin pesos o priorizadas por orden).
  2. **Modo cuantitativo (tabla LFC):** tabla estructurada (`gene`, `lfc`, opcionalmente `padj`) proveniente de análisis RNA-seq externos (hospitalarios, GEO, publicaciones), evaluable tanto en el espacio ranqueado como en el espacio continuo (Stage 2).
  - Parámetros opcionales: contexto celular, `top_k`, filtros clínicos y de seguridad biológica (estrés/promiscuidad).
- **Salidas requeridas:**
  - Ranking ordenado por **conectividad negativa calibrada ($\tau < 0$)**, donde los valores más negativos representan mayor potencial de reversión.
  - Diagnóstico de cobertura de la firma de entrada (porcentaje de genes de entrada reconocidos en el vocabulario del contexto y advertencia automática si la cobertura es insuficiente).
  - Desglose de genes revertidos frente a genes agravados (efectos en la misma dirección que la patología).
  - Alertas de citotoxicidad/estrés (cruciales en reversión para descartar fármacos que parecen revertir una firma proliferativa simplemente matando la célula), `promiscuity_score` y bloque `Provenance`.

### 3.3 Modo C — Modulación de Diana Específica (estilo CAR-T / `GPNMB`)

- **Objetivo funcional:** Dado uno o varios genes diana y una dirección deseada (`up` para sobreexpresar un antígeno de superficie como `GPNMB` y sensibilizar tumores a terapia CAR-T/ADC, o `down` para suprimir una oncoproteína como `EGFR` o `MYC`), identificar compuestos que produzcan un cambio fuerte en la diana con el menor impacto transcriptómico colateral (*off-target burden*) y sin inducir estrés tóxico genérico.
- **Contexto celular:** Seleccionable entre **`tahoe_solid`** (referencia para tumores sólidos como `GPNMB`/`EGFR`) y **`k562_aligned`**. El sistema debe reportar siempre la **expresión basal de la diana** en las células control del contexto elegido y advertir explícitamente si la diana está ausente o cerca de cero (por ejemplo, buscar represión de `EGFR` en `k562`, donde `EGFR = 0.000`).
- **Entradas:**
  - `target_genes`: uno o más símbolos HGNC.
  - `direction`: `up` (inducción) o `down` (represión).
  - Preferencias opcionales: contexto celular, peso de penalización *off-target*, filtros de citotoxicidad y `top_k`.
- **Salidas requeridas:**
  - Ranking de compuestos priorizado por efecto en la diana balanceado por **`target_specificity_score`** (magnitud en la diana frente a la carga global *off-target* del transcriptoma).
  - Detalle del cambio predicho en la(s) diana(s) tanto en posición residual de Stage 1 como en magnitud $\Delta$/LFC de Stage 2, junto con el nivel basal de referencia.
  - Alertas de citotoxicidad (`viability_stress_score`) y promiscuidad, metadatos farmacológicos y bloque `Provenance`.

### 3.4 Capacidad Transversal — Simulación Directa (*Forward*) y Explicación Biológica

Como complemento a los 3 modos de búsqueda inversa sobre el catálogo precalculado:

- **Simulación *on-demand* (`simulate`):** Permite evaluar perturbaciones no presentes en el índice precalculado —incluyendo moléculas novedosas a partir de `SMILES` y concentración, *knockdowns* CRISPR adicionales o **perturbaciones combinatorias**— ejecutando inferencia en GPU local o remota (Modal). Toda salida de simulación directa debe etiquetarse explícitamente en `Provenance` como `zero_shot_OOD` cuando aplique y puede encadenarse inmediatamente como consulta para los Modos A, B o C.
- **Explicación de emparejamiento (`explain`):** Para cualquier par candidato (e.g., Gen–Fármaco o Enfermedad–Fármaco), expone los genes *leading-edge* responsables de la puntuación, ejecuta enriquecimiento funcional ligero sin API keys (`Enrichr` / `g:Profiler`), recupera metadatos conocidos del Broad Drug Repurposing Hub y aporta enlaces rápidos de literatura en `Europe PMC`.

---

## 4. Superficies de Producto (Contratos de Experiencia de Usuario)

### 4.1 Biblioteca Python (`phenocel`) y CLI

> *Nota de empaquetado:* En esta especificación se utiliza `phenocel` como nombre de paquete Python y binario CLI; la confirmación definitiva entre `phenocel` y `phenocell` antes de la publicación en PyPI queda registrada como verificación menor en [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md).

**Experiencia de usuario esperada:**

- **Instalación ligera Zero-GPU:** La instalación base en CPU permite descargar índices precalculados desde Hugging Face Datasets y ejecutar los Modos A, B y C en milisegundos usando NumPy puro (incluso el `ExpressionDecoder` de Stage 2 se ejecuta sin requerir PyTorch). El soporte de inferencia GPU local se ofrece como extra opcional.
- **API Python ergonómica:** Funciones y cliente de alto nivel simétricos a la CLI, devolviendo objetos estructurados convertibles a `dict`, `JSON` o `DataFrame`, siempre acompañados de su bloque `Provenance` y alertas.
- **Comandos CLI de v0.1:**

| Comando CLI | Modo / Función | Contrato de experiencia de usuario |
| :--- | :--- | :--- |
| `phenocel search` | **Modo A** (Fenocopias) | Recibe un gen HGNC (`--gene`), contexto (`k562_aligned` por defecto) y filtros; imprime tabla resumida con $\tau$, alertas y MoA o emite JSON (`--format json`). |
| `phenocel reverse` | **Modo B** (Reversión) | Recibe listas `--up` / `--down` o archivo de firma LFC (`--signature-file`), contexto (`tahoe_solid` por defecto); reporta cobertura de genes y ranking de reversores ($\tau < 0$). |
| `phenocel target` | **Modo C** (Diana específica) | Recibe `--gene(s)` y `--direction up\|down`; muestra expresión basal de la diana, efecto predicho, `target_specificity_score` y alertas de estrés. |
| `phenocel simulate` | Simulación *forward* | Recibe SMILES + concentración, gen CRISPR o combinación; invoca backend GPU (local o remoto Modal), devuelve perfil Stage 1/Stage 2 y marca `domain_status` en `Provenance`. |
| `phenocel serve-mcp` | Servidor MCP | Inicia `phenocel-mcp` en modo `--transport stdio` (local) o `--transport streamable-http` (red/remoto). |
| `phenocel export-report` | Reporte visual HTML | Toma un resultado JSON guardado (o ejecuta un cribado directo) y genera un reporte HTML autocontenido listo para compartir por correo o navegador. |

### 4.2 Servidor MCP (`phenocel-mcp`) y Recetas de Composición

El servidor MCP (implementado sobre FastMCP con soporte para `stdio` y `streamable-http`) expone **6 herramientas especializadas** y **recursos de documentación de solo lectura** diseñados para maximizar la precisión de los agentes científicos sin inflar su ventana de contexto.

#### Herramientas MCP (6)

1. **`search_phenocopies`** — Ejecuta el Modo A (CRISPR → Fármaco) en contexto alineado de linaje y devuelve candidatos con $\tau > 0$, alertas y `Provenance`.
2. **`reverse_disease_signature`** — Ejecuta el Modo B aceptando listas `up_genes`/`down_genes` o vectores/tablas LFC, devolviendo reversores ($\tau < 0$), cobertura génica y `Provenance`.
3. **`find_target_modulators`** — Ejecuta el Modo C para una o más dianas y dirección (`up`/`down`), reportando expresión basal, efecto en diana, especificidad *off-target* y alertas de citotoxicidad.
4. **`simulate_perturbation`** — Ejecuta simulación *forward* de un compuesto (SMILES + concentración), *knockdown* CRISPR o perturbación combinatoria (requiere backend GPU configurado o endpoint remoto Modal).
5. **`explain_match`** — Genera la explicación biológica estructurada de un candidato: genes *leading-edge*, rutas enriquecidas (`Enrichr`/`g:Profiler`), metadatos del Broad Repurposing Hub y referencias rápidas de `Europe PMC`.
6. **`export_report`** — Produce un archivo de reporte HTML autocontenido a partir de los resultados de cribado o simulación y devuelve su ruta y resumen ejecutivo.

#### Recursos MCP de Documentación (*MCP Resources*)

El servidor expone recursos de solo lectura consultables por cualquier agente antes o durante el análisis:
- **Guía de contextos celulares disponibles:** descripción de `tahoe_solid` y `k562_aligned`, linaje, cobertura génica y cuándo elegir cada uno.
- **Guía de interpretación científica y guardrails:** significado del $\tau$-score calibrado, umbrales de `promiscuity_score` y `viability_stress_score`, techo de señal (~49% en CellGemma) y reglas de interpretación `in_distribution` vs `zero_shot_OOD`.
- **Recetas de composición MCP:** patrones recomendados para encadenar `phenocel-mcp` con BioMCP y entornos como Biomni/ToolUniverse.

#### Recetas de Composición con BioMCP y Biomni / ToolUniverse

- **Receta 1 — Reposicionamiento de firma clínica (*PhenoCel + BioMCP*):**
  1. El agente invoca `phenocel-mcp:reverse_disease_signature` con la firma diferencial de un tumor sólido en `tahoe_solid`, filtrando candidatos con alerta de citotoxicidad o alta promiscuidad.
  2. Para los 3 candidatos principales, invoca `phenocel-mcp:explain_match` para confirmar las rutas biológicas revertidas.
  3. El agente pasa los compuestos seleccionados a **BioMCP** para consultar ensayos clínicos activos (`ClinicalTrials.gov`), seguridad/literatura en PubMed y biomarcadores asociados.
  4. Finalmente, genera el dossier con `phenocel-mcp:export_report`.
- **Receta 2 — Sensibilización de diana CAR-T (*PhenoCel + BioMCP*):**
  1. El agente llama a `phenocel-mcp:find_target_modulators(target_genes=["GPNMB"], direction="up", cell_context="tahoe_solid")` priorizando alta especificidad (`target_specificity_score`) y bajo estrés.
  2. Comprueba consistencia y evalúa un análogo novedoso mediante `phenocel-mcp:simulate_perturbation` (etiquetado `zero_shot_OOD`).
  3. Usa **BioMCP** para validar toxicidad conocida, estado regulatorio y antecedentes en literatura de inmunoterapia.
- **Receta 3 — Integración en flujos autónomos (*Biomni / ToolUniverse*):**  
  `phenocel-mcp` actúa como módulo determinista de cribado virtual dentro del registro de herramientas del agente, aportando filtros cuantitativos rápidos (<10 ms) antes de lanzar búsquedas bibliográficas costosas o diseño experimental.

### 4.3 Salidas Visuales Ligeras

Para ofrecer legibilidad inmediata sin caer en la sobreingeniería de una plataforma web pesada, PhenoCel provee dos superficies visuales ligeras:

1. **Reporte HTML autocontenido (CLI y MCP):**  
   Archivo `.html` único sin dependencias de servidor externo que incluye:
   - Banner visible de uso exclusivo en investigación (*Research-Use-Only*).
   - Resumen ejecutivo de la consulta y del contexto celular empleado.
   - Tabla de candidatos con indicadores visuales (*badges*) para $\tau$-score, `promiscuity_score`, `viability_stress_score`, fase clínica y `domain_status`.
   - Vista de genes *leading-edge* (concordantes/revertidos), rutas enriquecidas y enlaces a `Europe PMC`.
   - Bloque íntegro de `Provenance` y notas metodológicas sobre el techo de señal y verificación multi-línea.
2. **Mini-demo web Zero-GPU (Streamlit o Gradio en Hugging Face Space):**  
   Aplicación ligera desplegada en CPU sobre los índices públicos precalculados con tres pestañas correspondientes a los Modos A, B y C, ejemplos precargados listos en un clic (e.g., fenocopia en K562, firma patológica de muestra y modulación de `GPNMB`) y descarga directa del reporte HTML.

---

## 5. Guardrails Científicos Obligatorios (Requisitos No Negociables)

Los siguientes requisitos son **obligatorios en todas las superficies del producto** (API Python, CLI, servidor MCP, reporte HTML y mini-demo web). Ninguna respuesta o artefacto de PhenoCel puede omitirlos ni ocultarlos silenciosamente.

### 5.1 Uso Exclusivo de Investigación (*Research-Use-Only*)

- PhenoCel es una herramienta computacional para **generación y priorización de hipótesis de investigación básica y preclínica**.
- **No es un dispositivo médico ni una herramienta de diagnóstico o decisión terapéutica clínica.**
- Todo reporte HTML, recurso de documentación MCP e interfaz visual debe mostrar un aviso claro de *Research-Use-Only* recordando la necesidad de validación experimental en laboratorio húmedo.

### 5.2 Bloque de Procedencia (`Provenance`) en TODA Salida

Cada respuesta estructurada y cada reporte generado por PhenoCel **debe** incluir un bloque `Provenance` completo con, al menos, los siguientes campos:

| Campo obligatorio | Propósito y regla de producto |
| :--- | :--- |
| `model_id` | Identificador exacto y revisión del modelo base (e.g., `google/cellgemma-e4b`). |
| `precision` | Precisión numérica utilizada (`bf16` como estándar de referencia). Si la inferencia se ejecutó en `8-bit` o `4-bit`, el sistema **debe emitir un aviso automático explícito** señalando que se trata de inferencia cuantizada sujeta a posible pérdida de fidelidad. |
| `cell_context` | Contexto celular exacto consultado (e.g., `tahoe_solid`, `k562_aligned`) y su linaje de origen. |
| `decoder` | Identificador del `ExpressionDecoder` de Stage 2 aplicado (e.g., `tahoe`, `k562`). |
| `n_repeats` | Número de muestreos estocásticos promediados en Stage 1 para reducir varianza de generación. |
| `dose` | Concentración farmacológica exacta asociada al perfil (e.g., `0.5 uM` o `1.0 uM`), evitando resultados ciegos a dosis. |
| `domain_status` | Clasificación obligatoria **`in_distribution`** (perfiles del catálogo evaluados dentro del régimen cubierto) frente a **`zero_shot_OOD`** (moléculas SMILES novedosas, combinaciones no vistas o extrapolación fuera de distribución). |

### 5.3 Alertas Automáticas de Promiscuidad y Estrés / Citotoxicidad

1. **Promiscuidad farmacológica ($\tau$ calibrado):**  
   Todas las puntuaciones de conectividad en Modos A y B deben calibrarse empíricamente frente a la matriz real del catálogo biológico (`drug × drug`, siguiendo el principio de Subramanian et al., *Cell* 2017) y nunca frente a ruido sintético aleatorio. Cada compuesto reportará su `promiscuity_score` y activará una **alerta automática de alta promiscuidad** cuando presente conectividad espuria recurrente frente a firmas no relacionadas.
2. **Estrés celular y citotoxicidad (`viability_stress_score`):**  
   Inspirado en Szalai et al. (*NAR*, 2019), PhenoCel calculará y expondrá un `viability_stress_score` para cada compuesto, activando una **alerta automática de estrés/citotoxicidad** cuando el perfil transcripcional esté dominado por respuestas inespecíficas de toxicidad, apoptosis o detención general del ciclo celular. Asimismo, el catálogo estándar empleará una concentración moderada documentada (evitando el sesgo pan-tóxico habitual de `10 uM` por defecto).

### 5.4 Transparencia sobre el Techo de Señal y Consistencia Multi-Línea Celular

- **Techo de señal biológica:** PhenoCel debe comunicar con total transparencia (en reportes, documentación y recursos MCP) que `google/cellgemma-e4b` recupera aproximadamente **~49% de la señal biológica alcanzable** a través de sus 32 *splits* de evaluación oficial (frente al 33% del *baseline* medio y 31% del mejor modelo amplio previo). Aunque constituye un avance sólido para priorización *in silico*, existe ~51% de varianza biológica no capturada (microambiente tisular, farmacocinética, metabolismo in vivo, isoformas y heterogeneidad no modelada).
- **Consistencia multi-línea celular:** El producto debe recomendar de forma explícita contrastar los candidatos prioritarios en más de un contexto celular cuando sea biológicamente pertinente (por ejemplo, comprobar concordancia entre `tahoe_solid` y `k562_aligned`, y ampliar a nuevas líneas en versiones posteriores) antes de comprometer recursos experimentales.

---

## 6. Alcance Estricto v0.1 vs. No-Objetivos (Anti-Sobreingeniería)

Para entregar una `v0.1` científicamente rigurosa, rápida y mantenible, el alcance queda estrictamente acotado:

| En Alcance (`v0.1` — In-Scope) | Fuera de Alcance (`v0.1` — No-Objetivos) |
| :--- | :--- |
| Índices precalculados Zero-GPU para 2 contextos validados (`tahoe_solid` y `k562_aligned`) publicados en Hugging Face Datasets. | Soporte masivo inicial de decenas de líneas celulares sin calibración ni controles positivos verificados. |
| Biblioteca Python ligera `phenocel` (CPU + Stage 2 en NumPy puro) y CLI con 6 comandos (`search`, `reverse`, `target`, `simulate`, `serve-mcp`, `export-report`). | Instalación base dependiente de PyTorch (~2 GB), GPU obligatoria, Docker o bases de datos vectoriales (Qdrant, Milvus, Pinecone). |
| Servidor `phenocel-mcp` (FastMCP, `stdio` y `streamable-http`) con 6 herramientas core + recursos de documentación y recetas de composición con BioMCP. | Reimplementar gateways completos de PubMed, ClinicalTrials.gov, variantes clínicas o literatura profunda (delegado a BioMCP / Biomni). |
| Los 3 Modos core (A: Fenocopias, B: Reversión, C: Modulación de diana) + simulación *on-demand* (GPU local o serverless en Modal). | Plataforma web SaaS multiusuario, cuentas/autenticación, colas persistentes complejas o gestión de proyectos de laboratorio. |
| Guardrails científicos obligatorios en toda salida (`Provenance`, $\tau$ calibrado, `promiscuity_score`, `viability_stress_score`, aviso RUO y techo de señal). | Predicción clínica, dosificación terapéutica, modelado farmacocinético/ADMET completo o *fine-tuning* de pesos de CellGemma. |
| Enriquecimiento ligero sin API keys (`Enrichr`/`g:Profiler`, `Europe PMC`, Broad Repurposing Hub local) + Reporte HTML autocontenido + Mini-demo HF Space. | Visualizaciones bioinformáticas pesadas personalizadas (e.g., navegadores genómicos completos o visores 3D de *docking* molecular). |
| Suite de validación científica v0.1 (`MoA self-retrieval` global y estratificado, controles positivos en linaje alineado, cuantización Gate 5, reversión Modo B en 7 cohortes humanas `CREEDS/GEO` + `Open Targets 26.09` y cara a cara frente a `SigCom LINCS`). | Publicación de *benchmarks* clínicos prospectivos o validación experimental húmeda automatizada. |

---

## 7. Decisiones Abiertas Pendientes de Validación Empírica

Con el fin de evitar sobre-especificación prematura, las siguientes decisiones de producto y operación **quedan deliberadamente abiertas** hasta ejecutarse las pruebas piloto y *benchmarks* empíricos definidos en [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) y [SCIENTIFIC_METHODOLOGY.md](./SCIENTIFIC_METHODOLOGY.md):

1. **Motor de inferencia por lotes en Modal (`vLLM` vs `SGLang` vs `transformers` en lotes):** Sujeto a la verificación empírica de compatibilidad y ausencia de degradación con `Gemma4ForCausalLM` (`hidden_size_per_layer_input=256`, `vocab_size=282240`) en la prueba inicial de humo.
2. **Parámetros óptimos de muestreo para indexado (`n_repeats` y `max_new_tokens`):** La elección entre `n_repeats` (e.g., 3, 5 o 10) y el tope de tokens se fijará tras medir la distribución empírica de longitudes de salida y la estabilidad varianza/coste en el piloto inicial.
3. **Concentración estándar exacta del catálogo (`0.5 uM` vs `1.0 uM`) y configuración del brazo farmacológico en `k562_aligned`:** Se validará mediante un piloto de ~15 compuestos con controles positivos en K562 (e.g., Imatinib, Vorinostat, Everolimus) comparando `tahoe` renormalizado frente a `sciplex`.
4. **Tamaño final exacto del catálogo `v0.1`:** El número definitivo de compuestos del Broad Drug Repurposing Hub y de genes CRISPR (COSMIC / OpenTargets) se cerrará tras la canonicalización SMILES con RDKit y la intersección exacta con `kg_sentences.json`.
5. **Política de soporte de cuantización local (`8-bit` vs `4-bit NF4`):** La recomendación oficial para usuarios con GPU local limitada dependerá del benchmark empírico de cuantización evaluado con **PDS**, **DES / delta-Pearson en LFC** y **Jaccard/RBO Top-50** en Stage 1 (manteniendo embeddings génicos en `bf16`).
6. **Nombre definitivo en PyPI y librería visual ligera:** Confirmación final de disponibilidad del nombre de paquete (`phenocel` vs `phenocell`) y selección entre Streamlit o Gradio (y plantilla ligera del reporte HTML) antes del empaquetado de `v0.1`.
