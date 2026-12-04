# Metodología Científica, Contrato de CellGemma y Protocolo de Validación — PhenoCel

> **Alcance y fronteras documentales:** Este documento constituye la fuente de verdad de **PhenoCel** para la biología computacional, la formulación matemática de representación y *scoring*, el contrato empíricamente verificado de inferencia con `google/cellgemma-e4b` y los protocolos reproducibles de validación científica.
> Para la arquitectura de software, contratos de datos/esquemas, artefactos de índice y despliegue MCP, consúltese `ARCHITECTURE.md`. Para perfiles de usuario, casos de uso y alcance funcional, consúltese `FUNCTIONAL_SPEC.md`. Para el plan de ejecución por fases y criterios de entrega, consúltese `DEVELOPMENT_PLAN.md`.

---

## 1. Contrato Exacto de `google/cellgemma-e4b` (Verificado Empíricamente)

Todas las especificaciones de esta sección derivan de la inspección directa del repositorio oficial `google/cellgemma-e4b` (licencia Apache 2.0, pesos base `Gemma4ForCausalLM`, `model_type: "gemma4_text"`), su documentación oficial y sus artefactos binarios (`controls_sample.json`, `kg_sentences.json` y `decoders/<dataset>/*`).

### 1.1 Arquitectura Base y Formulación Residual en 2 Etapas

`google/cellgemma-e4b` se construye sobre **Gemma 4 E4B** (8B parámetros totales incluyendo tablas de *Per-Layer Embeddings* [PLE], 4.5B parámetros efectivos, 42 capas, atención híbrida con ventana deslizante de 512 tokens e interleaving global con *unified K/V* y *p-RoPE*, longitud de contexto de 16K tokens, `vocab_size: 282240`, `vocab_size_per_layer_input: 282240`, `tie_word_embeddings: true`, ~15.46 GB en 3 shards `bfloat16`). El tokenizador extiende el vocabulario base con **~19.881 símbolos génicos HGNC** codificantes de proteínas humanos, de modo que cada gen se codifica como un único token atómico en lugar de fragmentarse en subpalabras.

En lugar de predecir directamente la expresión post-perturbación completa, CellGemma descompone el problema mediante una **formulación residual respecto al desplazamiento medio del dataset (*mean-shift baseline*)** en dos etapas desacopladas:

1. **Línea base *mean-shift* ($\mathbf{b}$):** Dado un perfil basal de expresión celular $\mathbf{c} \in \mathbb{R}_{\ge 0}^{G}$ (en escala `log1p` normalizada por tamaño de librería) y el vector global promedio de cambio del dataset $\bar{\boldsymbol{\delta}}_{\text{global}} \in \mathbb{R}^{G}$ almacenado en `decoders/<dataset>/mean_delta_global.json`, se define:
   $$\mathbf{b} = \max\!\left(\mathbf{0},\; \mathbf{c} + \bar{\boldsymbol{\delta}}_{\text{global}}\right)$$
   Este término absorbe la respuesta inespecífica compartida por las perturbaciones del ensayo, permitiendo que el modelo generativo concentre su capacidad en el **residuo específico de la perturbación**.

2. **Stage 1 (`CellGemma` — Predicción Ordinal de Residuos):** Un único checkpoint autorregresivo cubre todos los datasets y modalidades (moléculas pequeñas, CRISPR simple y combinatorio, citoquinas y cohortes clínicas). A partir del prompt estructurado, genera una secuencia separada por espacios de tokens residuales firmados:
   - `+GENE`: gen con sobreexpresión residual respecto a $\mathbf{b}$.
   - `-GENE`: gen con subexpresión residual respecto a $\mathbf{b}$.

   **Semántica de orden:** La posición ordinal $r$ dentro de cada lista (`up` y `down`) codifica magnitud; los genes emitidos antes corresponden a cambios residuales mayores. Todo token cuyo símbolo en mayúsculas no pertenezca al conjunto de genes $G$ del dataset objetivo se descarta en el parseo (`parse_genes`).

3. **Stage 2 (`ExpressionDecoder` — Reconstrucción Continua Específica por Ensayo):** El repositorio provee **13 decodificadores MLP preentrenados** específicos por dataset bajo `decoders/<dataset>/`:
   - **Moléculas pequeñas:** `tahoe`, `l1000`, `emeraldbay`, `sciplex`.
   - **Perturbaciones genéticas CRISPR:** `hepg2`, `jurkat`, `k562`, `rpe1` (Nadig/Replogle), `norman`, `vcc`.
   - **Citoquinas y clínica:** `parse`, `dong`, `tisch`.

   Cada directorio contiene `config.json` (`input_dim = 12`, `hidden_dims = [32, 32, 32]`), `mean_delta_global.json` y `model.safetensors` (**12.1 KB** por decodificador).

#### Formulación Matemática Exacta del `ExpressionDecoder`

Para cada gen predicho $i \in \{1, \dots, G\}$ que aparece en las listas parseadas `up` (longitud $n_+ = |\text{up}|$) o `down` (longitud $n_- = |\text{down}|$) con indicador de polaridad $s_i \in \{1.0, 0.0\}$ (`is_up`) y rango 0-indexado $r_i \in \{0, 1, \dots\}$ dentro de su lista, se construye el vector de 12 características concatenando el vector *one-hot* de tarea residual (`mean_global` = posición 7):

$$\mathbf{f}_i = \left[s_i,\; r_i,\; n_+,\; n_-,\; 0,\; 0,\; 0,\; 0,\; 0,\; 0,\; 0,\; 1\right]^\top \in \mathbb{R}^{12}$$

El vector $\mathbf{f}_i$ se concatena con el valor escalar de línea base $b_i = \text{baseline}[i]$ (pasado al argumento `control_expression` durante `reconstruct()`):

$$\mathbf{z}_i = \begin{bmatrix} \mathbf{f}_i \\ b_i \end{bmatrix} \in \mathbb{R}^{13}$$

La red procesa $\mathbf{z}_i$ mediante `BatchNorm1d(13)`, tres bloques secuenciales `Linear -> ReLU` de dimensiones $13 \to 32 \to 32 \to 32$, y una proyección lineal final `Linear(32, 1)` para producir la activación cruda $x_i \in \mathbb{R}$:

$$x_i = \operatorname{MLP}\!\left(\operatorname{BatchNorm1d}(\mathbf{z}_i)\right)$$

Para garantizar matemáticamente que la expresión reconstruida nunca sea negativa ($\hat{y}_i = b_i + \hat{\delta}_i \ge 0$), se aplica una activación *soft-clamp* exponencial tipo ELU escalada por $b_i$, con constante numérica $\varepsilon = 10^{-6}$ y tope de exponente $M = 88.0$ (`max_exp_arg`):

$$b_{i,\text{safe}} = b_i - \begin{cases} \varepsilon & \text{si } x_i \ge 0 \\ -\varepsilon & \text{si } x_i < 0 \end{cases}$$

$$\Delta_i^{\text{neg}} = b_{i,\text{safe}} \cdot \left(\exp\!\left(\min\!\left(\frac{x_i}{b_{i,\text{safe}}},\; M\right)\right) - 1\right)$$

$$\hat{\delta}_i = \begin{cases} x_i + \varepsilon & \text{si } x_i > 0 \\ \Delta_i^{\text{neg}} + \varepsilon & \text{si } x_i \le 0 \end{cases}$$

**Prueba de no negatividad:** Cuando $x_i > 0$, se cumple $\hat{\delta}_i > 0$ y, dado que $b_i \ge 0$, resulta $\hat{y}_i = b_i + \hat{\delta}_i > 0$. Cuando $x_i \le 0$, se tiene $b_{i,\text{safe}} = b_i + \varepsilon > 0$ y $x_i / b_{i,\text{safe}} \le 0$, por lo que $\exp(x_i / b_{i,\text{safe}}) \in (0, 1]$ y:

$$\hat{y}_i = b_i + \Delta_i^{\text{neg}} + \varepsilon = (b_i + \varepsilon) \cdot \exp\!\left(\frac{x_i}{b_i + \varepsilon}\right) > 0$$

Para genes no emitidos en Stage 1 se fija $\hat{\delta}_i = 0$. Finalmente, la expresión post-perturbación reconstruida y el cambio logarítmico predicho (en escala `log1p`) son:

$$\hat{\mathbf{y}} = \mathbf{b} + \hat{\boldsymbol{\delta}}, \qquad \widehat{\text{LFC}} = \hat{\mathbf{y}} - \mathbf{c}$$

> **Nota de reproducibilidad numérica:** Dado que cada `ExpressionDecoder` consta únicamente de `BatchNorm1d` (en modo evaluación), cuatro transformaciones afines con `ReLU` y la función elemental `exp` (~12.1 KB de parámetros), PhenoCel reproduce Stage 2 con equivalencia numérica en NumPy puro a partir de `model.safetensors`, eliminando dependencias pesadas de PyTorch en los modos sin GPU (véase `ARCHITECTURE.md`).

---

### 1.2 Plantilla Estricta de Prompt y Parámetros de Generación

`google/cellgemma-e4b` es un modelo **estrictamente no conversacional**. No soporta *system prompts*, preguntas en lenguaje libre ni etiquetas de razonamiento (`<|think|>`). Cualquier desviación del formato de entrenamiento degrada la calidad de predicción.

1. **Envoltorio exacto de turno Gemma 4 y tokenización:**
   ```text
   <bos><|turn>user
   {prompt}<turn|>
   <|turn>model
   ```
   Debe tokenizarse obligatoriamente con `add_special_tokens=False` para evitar la duplicación del token `<bos>`.

2. **Parámetros oficiales de muestreo:**
   - `do_sample = True`
   - `temperature = 0.7`
   - `max_new_tokens = 8192` *(tope oficial; el recorte óptimo para indexación masiva se calibra empíricamente, Sección 5.2)*
   - `eos_token_id = [tokenizer.eos_token_id, eot_id]`, donde `eot_id = tokenizer.convert_tokens_to_ids("<turn|>")`.

3. **Preámbulo literal (*verbatim*):**
   ```text
   Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.
   ```

4. **Estructura exacta de `{prompt}`:**
   ```text
   {PREAMBLE}

   {perturbation_text}

   Source: {top_1000_ctrl_genes}

   Mean Global prediction: {top_1000_baseline_genes}
   Target: 
   ```
   donde `Source:` y `Mean Global prediction:` contienen los símbolos HGNC en mayúsculas de los **top 1.000 genes con expresión estrictamente positiva** (`v[i] > 0`), ordenados de mayor a menor expresión y separados por un espacio simple, construidos sobre $\mathbf{c}$ y $\mathbf{b} = \max(\mathbf{0}, \mathbf{c} + \bar{\boldsymbol{\delta}}_{\text{global}})$ respectivamente.

5. **Formatos canónicos de `{perturbation_text}` por modalidad:**
   - **Molécula pequeña:**
     ```text
     Drug name: Panobinostat
     Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1
     Concentration: 0.5 uM
     ```
   - **Knockdown genético (CRISPR):**
     ```text
     Gene knockdown: {kg_sentences[GENE]}
     ```
     Debe emplearse obligatoriamente la oración de grafo de conocimiento extraída de `kg_sentences.json` (30.8 MB en el repositorio oficial), y **nunca** el símbolo génico desnudo.
   - **Citoquinas:** Símbolo génico seguido de su entrada correspondiente en `kg_sentences.json` (p. ej., `IFNG` más su oración descriptiva).
   - **Tratamientos clínicos:** Nombre del tratamiento en texto plano.
   - **Perturbaciones combinatorias:** Concatenación secuencial de cada bloque completo en su formato individual (p. ej., dos bloques consecutivos `Gene knockdown: ...` para perturbaciones genéticas duales).

---

### 1.3 Hallazgos Empíricos de `controls_sample.json`: Escala de Normalización e Incompatibilidad de Linaje

La inspección directa del archivo oficial `controls_sample.json` (65.2 MB) reveló dos restricciones biológicas y numéricas críticas que condicionan todo el diseño científico de PhenoCel:

1. **Cobertura y solapamiento génico:** El archivo incluye únicamente dos conjuntos de células control de referencia: `tahoe` (100 células, 19.720 genes) y `k562` (100 células, 18.238 genes). Ambos comparten **18.127 genes** (el **99.4%** del vocabulario de `k562` está presente en `tahoe`).

2. **Discrepancia de ~8$\times$ en la escala de normalización de UMIs:**
   Al invertir `log1p` mediante $\sum_i \operatorname{expm1}(c_i)$ sobre las células de control, se observa que cada ensayo utiliza un tamaño de librería objetivo diferente:

   | Dataset en `controls_sample.json` | Genes ($G$) | Células | $\sum_i \operatorname{expm1}(c_i)$ exacta | Máximo `log1p` | Identidad biológica dominante |
   | :--- | :---: | :---: | :---: | :---: | :--- |
   | `tahoe` | 19.720 | 100 | **1.543,0 UMIs** | `3.340` | Tumor sólido epitelial |
   | `k562` | 18.238 | 100 | **12.142,0 UMIs** | `6.656` | Eritroleucemia crónica ($Ph^+$) |

   Debido a este factor de $\approx 7.87\times$ en el denominador de normalización, los vectores `log1p` crudos y sus respectivos `ExpressionDecoder` **no son intercambiables directamente entre `k562` y `tahoe`**.

3. **Demostración empírica de incompatibilidad de linaje celular:**
   La expresión basal media de marcadores canónicos en `controls_sample.json` confirma que ambos conjuntos representan estados celulares biológicamente ortogonales:

   | Gen marcador | Rol biológico / Linaje | Expresión basal en `tahoe` (`log1p`) | Expresión basal en `k562` (`log1p`) | Consecuencia biológica |
   | :--- | :--- | :---: | :---: | :--- |
   | `EGFR` | Receptor epitelial (tumor sólido) | **0.895** | **0.000** | Ausente en K562; un inhibidor de EGFR no tiene diana expresada en K562 |
   | `KRT7` | Citoqueratina epitelial | **0.462** | ~0 | Marcador epitelial exclusivo de tumor sólido |
   | `VIM` | Vimentina (mesenquimal / sólido) | **1.081** | bajo | Arquitectura citoesquelética diferenciada |
   | `GPNMB` | Glicoproteína transmembrana (tumor sólido) | **0.001** | — | Nivel basal muy bajo en muestra promedio `tahoe` |
   | `BCR` | Fusión oncogénica $BCR\text{-}ABL1$ ($Ph^+$) | **0.031** | **0.187** | Dependencia oncogénica propia de K562 |
   | `ABL1` | Tirosina quinasa $BCR\text{-}ABL1$ | bajo | **0.359** | Diana primaria de Imatinib/Dasatinib en K562 |
   | `HBG2` | Hemoglobina fetal (eritroide) | ~0 | **2.503** | Identidad eritroleucémica de K562 |
   | `MYC` | Factor de transcripción oncogénico | moderado | **1.364** | Alta actividad transcripcional basal en K562 |
   | `HDAC1` | Histona deacetilasa clase I | moderado | **1.272** | Expresión robusta y modulable en K562 |

**Conclusión de diseño:** Comparar ingenuamente knockdowns CRISPRi simulados en K562 contra perfiles farmacológicos simulados en células epiteliales de `tahoe` confunde la biología del mecanismo de acción con la identidad del linaje celular.

---

## 2. Estrategia de Alineamiento de Linaje y Espacio Dual (*Cross-Modality*)

### 2.1 Contextos Celulares Complementarios (`tahoe_solid` y `k562_aligned`)

Para resolver simultáneamente la búsqueda farmacológica en tumores sólidos y la comparación rigurosa CRISPRi $\leftrightarrow$ molécula pequeña sin sesgo de linaje, PhenoCel define dos contextos de referencia complementarios:

#### Contexto 1: `tahoe_solid` (Tumor Sólido Nativo)
Emplea directamente las células control de `tahoe` ($\sum \operatorname{expm1} = 1543.0$ UMIs, 19.720 genes) con el decodificador `tahoe`. Es el contexto canónico para:
- Reversión de firmas transcripcionales de enfermedades/tumores sólidos (Modo B).
- Modulación dirigida de dianas epiteliales o de tumor sólido como `EGFR` o `GPNMB` (Modo C).
- Benchmark de recuperación de mecanismo de acción (*MoA Self-Retrieval*, Benchmark 1).

#### Contexto 2: `k562_aligned` (Alineamiento Matemático de Linaje para *Cross-Modality*)
Garantiza que las perturbaciones genéticas CRISPRi y las perturbaciones químicas se evalúen sobre el **mismo sustrato celular basal (K562)**:
- **Rama CRISPRi:** Se ejecuta de manera nativa sobre las células control de `k562` ($\sum \operatorname{expm1} = 12142.0$ UMIs) utilizando el decodificador `k562` y las descripciones de `kg_sentences.json`.
- **Rama Molécula Pequeña (Renormalización `12.142 -> 1.543` UMIs):** Se toman las **mismas células control de `k562`**, se proyectan sobre los **18.127 genes compartidos** $\mathcal{G}_{\text{común}} = \mathcal{G}_{\text{k562}} \cap \mathcal{G}_{\text{tahoe}}$ y se renormalizan exactamente a la escala de librería esperada por `tahoe`:

  $$u_i = \exp\!\left(c_i^{\text{k562}}\right) - 1, \qquad \forall i \in \mathcal{G}_{\text{común}}$$

  $$\tilde{u}_i = u_i \cdot \frac{1543.0}{\sum_{j \in \mathcal{G}_{\text{común}}} u_j}$$

  $$c_i^{\text{k562}\to\text{tahoe}} = \begin{cases} \ln(1 + \tilde{u}_i) & \text{si } i \in \mathcal{G}_{\text{común}} \\ 0 & \text{si } i \in \mathcal{G}_{\text{tahoe}} \setminus \mathcal{G}_{\text{común}} \end{cases}$$

**Justificación matemática y empírica:**
1. **Invarianza estricta de identidad celular en `Source:`:** Como el factor $\alpha = 1543.0 / \sum_{j \in \mathcal{G}_{\text{común}}} u_j > 0$ es estrictamente positivo y $u \mapsto \ln(1 + u)$ es estrictamente creciente en $\mathbb{R}_{\ge 0}$, el ordenamiento relativo de los genes expresados en `Source:` se preserva con exactitud. El modelo recibe la identidad transcriptómica hematopoyética de K562 (`HBG2`, `MYC`, `HDAC1`, `BCR`, `ABL1`, con `EGFR = 0`).
2. **Compatibilidad de escala con el decodificador `tahoe`:** Al reajustar la suma de UMIs a `1543.0`, el cálculo de la línea base $\mathbf{b} = \max(\mathbf{0}, \mathbf{c}^{\text{k562}\to\text{tahoe}} + \bar{\boldsymbol{\delta}}_{\text{global}}^{\text{tahoe}})$ y la entrada $b_i$ del `ExpressionDecoder` de `tahoe` operan dentro del soporte numérico de entrenamiento.
3. **Respaldo en benchmarks oficiales de generalización:** En la evaluación oficial de CellGemma, el dominio `tahoe` alcanza **Pearson $\Delta = 0.73 \pm 0.01$ en *Unseen Cell Line*** (frente a `0.59 ± 0.02` del *Mean Shift Baseline*), superando ampliamente a `sciplex` (`0.23–0.28`) y `l1000` (`0.15–0.38`). *(La comparación empírica directa entre `tahoe` renormalizado y `sciplex` nativo en K562 permanece como puerta de validación piloto; Sección 5.2).*

---

### 2.2 Representación en Espacio Dual

Para combinar invarianza frente a artefactos de ensayo con interoperabilidad hacia datos experimentales externos, cada perturbación se representa simultáneamente en dos espacios complementarios:

#### Espacio Primario — Stage 1 (Invariante de Ensayo y Escala)
Opera directamente sobre las listas ordenadas residuales `+GENE` / `-GENE` de Stage 1 en el vocabulario HGNC común (~19.881 genes), eludiendo diferencias de calibración o amplitud entre decodificadores (`k562` vs `tahoe`).

Para una réplica estocástica $m \in \{1, \dots, N\}$ muestreada a `temperature = 0.7`, cada gen $g$ ubicado en la posición 1-indexada $r_{g,m} \in \{1, 2, \dots\}$ de su lista de polaridad recibe un **peso de rango recíproco logarítmico**:

$$w_{g,m} = s_{g,m} \cdot \frac{1}{\log_2(r_{g,m} + 1)}, \qquad s_{g,m} = \begin{cases} +1 & \text{si } g \in \text{up}_m \\ -1 & \text{si } g \in \text{down}_m \\ 0 & \text{si } g \notin \text{up}_m \cup \text{down}_m \end{cases}$$

De este modo, el primer gen predicho ($r = 1$) recibe peso $\pm 1.0$, el tercero $\pm 0.50$, el séptimo $\pm 0.333$ y el rango 100 recibe $\pm 0.150$, reflejando la caída sublineal de confianza y magnitud de los rangos residuales.

**Agregación por consenso multi-repetición ($N$ repeticiones):**
Dado el carácter estocástico del muestreo oficial (`do_sample = True, temperature = 0.7`), una única generación presenta varianza en la cola de DEGs. Promediando sobre $N$ generaciones independientes (distribuidas sobre un panel fijo de células control representativas del contexto), la firma consenso dispersa se define como:

$$\bar{w}_g = \frac{1}{N} \sum_{m=1}^{N} w_{g,m}$$

Complementariamente, se registra la **estabilidad direccional de réplica**:

$$\pi_g = \frac{1}{N} \left| \sum_{m=1}^{N} s_{g,m} \right| \in [0, 1]$$

Si un gen aparece de manera inconsistente o invierte signo entre repeticiones, su peso medio $\bar{w}_g$ y su estabilidad $\pi_g$ se amortiguan automáticamente, reteniendo el núcleo reproducible de la respuesta transcripcional.

#### Espacio Secundario — Stage 2 (Continuo e Interoperable con RNA-seq Externo)
Opera sobre el vector continuo $\widehat{\text{LFC}} = \frac{1}{N} \sum_{m=1}^{N} (\hat{\mathbf{y}}_m - \mathbf{c}_m)$ reconstruido por Stage 2. Para comparar perfiles entre modalidades distintas o recibir **firmas diferenciales externas de RNA-seq** (cohortes hospitalarias, experimentos *bulk* o publicaciones en Modo B), ambos perfiles se intersectan sobre su soporte génico común $\mathcal{G}_{\text{int}} = \mathcal{G}_{\text{query}} \cap \mathcal{G}_{\text{ref}}$ y cada perfil $\mathbf{x} \in \mathbb{R}^{|\mathcal{G}_{\text{int}}|}$ se transforma mediante **Z-score robusto basado en mediana y MAD**:

$$\operatorname{MAD}(\mathbf{x}) = \operatorname{mediana}_{g \in \mathcal{G}_{\text{int}}}\!\left(\left|x_g - \operatorname{mediana}(\mathbf{x})\right|\right)$$

$$z_g = \frac{x_g - \operatorname{mediana}(\mathbf{x})}{1.4826 \cdot \operatorname{MAD}(\mathbf{x}) + \epsilon}$$

La constante $1.4826 \approx 1/\Phi^{-1}(0.75)$ garantiza consistencia asintótica con la desviación estándar bajo normalidad, mientras que la mediana y el MAD impiden que genes extremos (p. ej., choques térmicos o ribosomales) distorsionen la escala global. En el caso degenerado donde $\operatorname{MAD}(\mathbf{x}) = 0$ (vectores muy dispersos con más del 50% de ceros), el denominador recurre a la desviación estándar robusta sobre el soporte no nulo (o rango intercuartílico escalado) para preservar la estabilidad numérica.

---

## 3. Formulación Matemática de Scoring, Calibración y Guardrails Biológicos

### 3.1 Métricas de Conectividad Truncadas (`XSum` y `XCos` sobre Top-$N$)

En transcriptómica de perturbaciones, la gran mayoría de los ~20.000 genes permanece cerca de cero o refleja ruido basal de fondo. La literatura de benchmarking sistemático en reposicionamiento de fármacos (Cheng et al., *BMC Bioinformatics* 2014; Yang et al., *eLife* 2022; Zhang et al., *Bioinformatics* 2024) demuestra de forma consistente que las métricas restringidas a los extremos más informativos (**Top-$N$**, con tamaño óptimo empírico **$N \approx 100\text{--}150$ genes por polaridad**) superan significativamente a las medidas de transcriptoma completo (como el coseno ingenuo sobre los 20.000 genes) tanto en recuperación de MoA como en eficacia predictiva de reversión.

Sea $\mathbf{q}$ la firma de consulta (*query*) cuyos conjuntos extremos son:
- $U_q$: los Top-$N$ genes con mayor señal positiva ($q_g > 0$, $|U_q| \le N$).
- $D_q$: los Top-$N$ genes con mayor señal negativa ($q_g < 0$, $|D_q| \le N$).
- $S_q = U_q \cup D_q$: soporte extremo total ($|S_q| \le 2N$).

Sea $\mathbf{r}_k$ el vector de referencia del compuesto $k$ del catálogo (vector consenso $\bar{\mathbf{w}}^{(k)}$ en Espacio Primario Stage 1, o vector $z$-robusto $\mathbf{z}^{(k)}$ en Espacio Secundario Stage 2):

1. **`XSum` (*eXtreme Sum* — Cheng et al. 2014; Yang et al. *eLife* 2022):**
   Mide la suma neta direccional de la respuesta del compuesto de referencia sobre los genes extremos de la consulta:
   $$\operatorname{XSum}(\mathbf{q}, \mathbf{r}_k) = \sum_{g \in U_q} r_{k,g} - \sum_{g \in D_q} r_{k,g}$$
   - Valores fuertemente **positivos** indican **mimetismo / fenocopia** (Modo A: fármaco que imita una perturbación CRISPRi).
   - Valores fuertemente **negativos** indican **reversión transcripcional** (Modo B: fármaco que invierte una firma de enfermedad).

2. **`XCos` (*eXtreme Cosine* — Cheng et al. 2014; Zhang et al. *Bioinformatics* 2024):**
   Mide la alineación angular ponderada por magnitud/rango restringida estrictamente al soporte extremo $S_q$:
   $$\operatorname{XCos}(\mathbf{q}, \mathbf{r}_k) = \frac{\sum_{g \in S_q} q_g \, r_{k,g}}{\sqrt{\sum_{g \in S_q} q_g^2} \cdot \sqrt{\sum_{g \in S_q} r_{k,g}^2} + \epsilon} \in [-1, +1]$$
   A diferencia de `XSum`, `XCos` penaliza la desalineación de amplitudes relativas dentro de $S_q$ y es invariante al escalado global de $\mathbf{r}_k$.

3. **Correlación de Spearman ($\rho$) en Espacio Secundario (Stage 2):**
   Evaluada sobre $S_q \cap \mathcal{G}_{\text{ref}}$ como métrica no paramétrica secundaria robusta frente a transformaciones monótonas desconocidas en firmas RNA-seq externas.

---

### 3.2 Calibración Empírica del $\tau$-Score y `promiscuity_score`

Los puntajes crudos (`XSum`, `XCos`) no son directamente comparables entre compuestos distintos del catálogo porque algunos fármacos inducen cambios transcripcionales masivos y de amplio espectro, obteniendo sistemáticamente magnitudes altas frente a casi cualquier consulta.

#### Por qué NO se calibra contra ruido sintético aleatorio
Generar distribuciones nulas permutando símbolos génicos al azar asume independencia entre genes. Sin embargo, los programas transcripcionales humanos están altamente correlacionados en módulos co-regulados (ciclo celular, síntesis ribosomal, inflamación, metabolismo). Bajo una hipótesis nula sintética independiente, casi cualquier perturbación biológica real produce $p$-valores espurios extremadamente pequeños ($p \ll 10^{-8}$), lo que invalida la priorización práctica.

#### Calibración sobre la Matriz Biológica Real Todo-contra-Todo (`drug × drug`)
Siguiendo el marco de conectividad de CMap (Subramanian et al., *Cell* 2017), para un catálogo indexado de $K$ perturbaciones de referencia $\{\mathbf{r}_1, \dots, \mathbf{r}_K\}$ se precomputa la matriz empírica real todo-contra-todo:

$$S_{j,k} = \operatorname{score}(\mathbf{r}_j, \mathbf{r}_k), \qquad \forall j, k \in \{1, \dots, K\},\; j \neq k$$

Dado un puntaje crudo $s = \operatorname{score}(\mathbf{q}, \mathbf{r}_k)$ entre la consulta $\mathbf{q}$ y el compuesto de referencia $k$, el **$\tau$-score** ($\tau \in [-100, +100]$) cuantifica el porcentaje de perturbaciones biológicas reales del catálogo cuya conectividad absoluta con el compuesto $k$ es estrictamente menor que $|s|$, preservando el signo de $s$:

$$\tau(\mathbf{q}, \mathbf{r}_k) = \operatorname{sign}(s) \cdot \frac{100}{K - 1} \sum_{\substack{j=1 \\ j \neq k}}^{K} \mathbb{I}\!\left(\left|S_{j,k}\right| < |s|\right)$$

- $\tau = +95$ indica que la consulta $\mathbf{q}$ muestra mayor similitud (mimetismo) con el compuesto $k$ que el 95% de todas las perturbaciones biológicas reales del catálogo.
- $\tau = -95$ indica que $\mathbf{q}$ muestra mayor oposición (reversión) con el compuesto $k$ que el 95% de las perturbaciones del catálogo.
- Por convención estándar de CMap, $|\tau| \ge 90$ define el umbral orientativo de alta conectividad específica.

#### Índice de Promiscuidad (`promiscuity_score`)
Para exponer de forma transparente si un compuesto $k$ tiende a conectarse indiscriminadamente con múltiples firmas no relacionadas, se calcula su tasa de conectividad extrema frente al fondo global del catálogo. Sea $\theta_{0.95}$ el percentil 95 de todos los valores absolutos fuera de la diagonal $\{|S_{a,b}| : a \neq b\}$ del catálogo:

$$\text{promiscuity\_score}(k) = \frac{1}{K - 1} \sum_{\substack{j=1 \\ j \neq k}}^{K} \mathbb{I}\!\left(\left|S_{j,k}\right| \ge \theta_{0.95}\right) \in [0, 1]$$

Un compuesto promedio tiene $\text{promiscuity\_score} \approx 0.05$; compuestos con actividad pan-transcripcional masiva (p. ej., inhibidores HDAC de amplio espectro, bloqueadores del proteasoma o agentes genotóxicos) exhiben valores elevados ($\gg 0.15$) y quedan marcados explícitamente en los resultados.

---

### 3.3 Guardrails Biológicos: Viabilidad/Citotoxicidad, Dosis y Especificidad de Diana

#### 1. Guardrail de Viabilidad y Citotoxicidad (`viability_stress_score`)
Szalai et al. (*Nucleic Acids Research*, 2019) demostraron que la muerte celular y la pérdida de viabilidad inducen una **firma transcripcional conservada de estrés y arresto proliferativo** que domina los perfiles de fármacos citotóxicos y de knockdowns de genes esenciales. Sin un control explícito, esta firma genera dos modos de fallo clásicos:
- **Falso mimetismo (Modo A):** Emparejar un knockdown letal con venenos mitóticos o inhibidores del proteasoma sin relación mecanicista real.
- **Falsa reversión tumoral (Modo B):** Priorizar agentes puramente citotóxicos como "reversores" de firmas de cáncer solo porque reprimen globalmente genes de ciclo celular (`MKI67`, `TOP2A`, `CDK1`, `BIRC5`) e inducen estrés integrado (`DDIT3`, `ATF3`, `ATF4`, `CDKN1A`, `GADD45A`, `HSPA1A`).

PhenoCel calcula para cada perturbación un `viability_stress_score` proyectando su perfil sobre un vector consensuado de estrés/viabilidad $\mathbf{v}_{\text{stress}}$ (con pesos positivos en marcadores canónicos de apoptosis, arresto de ciclo celular y respuesta integrada al estrés [ISR/UPR], y pesos negativos en marcadores de proliferación activa $S/G_2/M$, siguiendo Szalai et al. 2019), estandarizado respecto a la distribución del catálogo:

$$v_k = \frac{\mathbf{r}_k^\top \mathbf{v}_{\text{stress}}}{\|\mathbf{r}_k\|_2 \, \|\mathbf{v}_{\text{stress}}\|_2 + \epsilon}, \qquad \text{viability\_stress\_score}(k) = \frac{v_k - \operatorname{mediana}(\mathbf{v})}{1.4826 \cdot \operatorname{MAD}(\mathbf{v}) + \epsilon}$$

Cualquier compuesto que supere el umbral de alerta empírico (referencia inicial $Z_{\text{stress}} > 2.0$, verificable sobre controles citotóxicos conocidos) se etiqueta explícitamente con una advertencia de confusión por citotoxicidad en lugar de ser eliminado silenciosamente.

#### 2. Control de Efecto de Dosis / Concentración
Como evidencia Tahoe-100M (*Cell*), el perfil transcripcional de un mismo compuesto varía sustancialmente con la concentración: dosis elevadas (`10 uM`, habituales en cribados históricos) saturan dianas secundarias y disparan toxicidad inespecífica. PhenoCel:
- Registra explícitamente la concentración exacta inyectada en el prompt (`Concentration: X uM`) en los metadatos de cada índice.
- Emplea una **concentración estándar moderada** (`0.5 uM` o `1.0 uM`, a fijar mediante piloto empírico; Sección 5.2) evitando `10 uM` como valor por defecto.
- Permite simulaciones de curva dosis-respuesta bajo demanda para distinguir modulación específica de toxicidad dependiente de concentración.

#### 3. Especificidad de Diana (`target_specificity_score`, Modo C)
Cuando se buscan compuestos capaces de modular un conjunto de genes diana $T \subset \mathcal{G}$ con direcciones terapéuticas deseadas $\sigma_g \in \{+1, -1\}$ (p. ej., inducir `GPNMB` al alza para sensibilización CAR-T o reprimir `EGFR` a la baja), un fármaco citotóxico que desploma miles de genes obtendría una señal elevada en $T$ a costa de una perturbación masiva *off-target*. Para penalizar la carga colateral transcriptómica, PhenoCel define la relación entre la señal dirigida en $T$ y la norma $L_2$ media cuadrática fuera de la diana ($T^c = \mathcal{G} \setminus T$):

$$\text{target\_specificity\_score}(\mathbf{r}_k, T) = \frac{\frac{1}{|T|} \sum_{g \in T} \sigma_g \, r_{k,g}}{\sqrt{\frac{1}{|T^c|} \sum_{g \in T^c} r_{k,g}^2} + \epsilon}$$

Un puntaje alto exige simultáneamente fuerte modulación en la dirección terapéutica sobre $T$ y baja energía de perturbación *off-target* en $T^c$.

---

## 4. Protocolo de Validación Científica (Benchmarks Reproducibles)

La validez científica de PhenoCel no se asume a partir de los resultados publicados por `google/cellgemma-e4b`; se verifica mediante cuatro benchmarks reproducibles diseñados bajo estándares metodológicos de 2026 (congelados con trazabilidad 1:1 en `benchmarks/results_v0.1.json`).

### 4.1 Benchmark 1 — *MoA Self-Retrieval* (Broad Drug Repurposing Hub)

- **Fuente de verdad anotada:** Broad Drug Repurposing Hub (Corsello et al., *Nature Medicine* 2017), restringido al subconjunto de compuestos en fases clínicas avanzadas (`Launched` y `Phase 3`) con SMILES válido canonicalizado por RDKit y pertenecientes a clases de Mecanismo de Acción (MoA) con al menos 2 compuestos independientes en el catálogo.
- **Contexto principal:** `tahoe_solid` (con réplica diagnóstica en `k562_aligned`).
- **Procedimiento:** Evaluación *leave-one-out* sobre el catálogo: cada compuesto $q$ actúa como consulta para recuperar los restantes compuestos $k \neq q$ que comparten su misma etiqueta $\text{MoA}(k) = \text{MoA}(q)$.
- **Métricas:**
  - **AUROC** (macro-promediado por clase MoA para evitar dominio de clases grandes, y micro-global).
  - **Recall@10** (proporción de compuestos de la misma clase MoA recuperados dentro de los 10 primeros lugares).
- **Matriz de ablación obligatoria:**
  1. **Stage 1 `XSum` (Top-$N$, $N \in \{100, 150\}$)** con calibración $\tau$ *(candidato primario)*.
  2. **Stage 1 `XCos` (Top-$N$, $N \in \{100, 150\}$)** con calibración $\tau$.
  3. **Stage 2 `XSum` / `XCos` / Spearman $\rho$** sobre $\widehat{\text{LFC}}$ Z-estandarizado.
  4. **Línea base ingenua:** Similitud coseno sobre el transcriptoma completo (~19.720 genes en Stage 2).
- **Control de confusión por viabilidad:** Todas las métricas se reportan tanto en el conjunto completo como estratificando/filtrando compuestos con `viability_stress_score` elevado, demostrando que el rendimiento de recuperación refleja biología de MoA y no agrupamiento espurio de agentes citotóxicos.
- **Estratificación biológica pre-registrada a-priori (`S3C`, sin filtrado post-hoc por score):** Dado que `core_clinical` (`2,759` compuestos) incluye una elevada proporción de fármacos sistémicos/SNC, cardiovasculares y anti-infecciosos cuyas dianas no existen o no se expresan en monocultivo tumoral, PhenoCel añade tres ejes de estratificación estrictamente a-priori manteniendo **$\tau$ congelado** y usando como modo primario `query_stratum_over_full_cohort_pool` (consultas en el estrato $S$ frente al pool constante del cohorte completo para mantener denominador idéntico en `Recall@10`/`MRR`/`AUROC`, más `within_stratum_pool` diagnóstico):
  1. **Expresión basal de la diana (`target_expression_strata`):** cruce de `known_targets` con la expresión basal media de las 100 células control en `controls_sample.json` (mismo umbral S2A `>= 0.10`): `expressed_target`, `low_or_unexpressed_target` (incluyendo diagnóstico `strictly_zero_target`) y `no_annotated_human_target` (control negativo interno). En `non_toxic_z_le_2`, `expressed_target` eleva `stage1_xsum_n150_tau` a `mAUC=0.5910` (`mR10=0.0792`, `+0.0429` sobre coseno completo ingenuo `0.5481`) en `tahoe_solid` y a `mAUC=0.5851` (`mR10=0.0823`) frente a `0.5273` en `low_or_unexpressed_target` (`+0.0578` de separación biológica) en `k562_aligned`.
  2. **Actividad transcripcional intrínseca (`transcriptional_activity_strata`, análogo `TAS` de Subramanian et al., *Cell* 2017):** cuartiles `Q1..Q4` de `stage2_l2_norm` ($\|\frac{1}{N}\sum_m \Delta_m\|_2$), cuya identidad cuadrática combina amplitud y coherencia direccional entre las 5 réplicas evitando la dilución por tamaño de soporte observada en `stage1_mean_directional_stability` (`r(stab, stage1_nnz) = -0.4607` en `tahoe_solid`) y permaneciendo casi ortogonal a toxicidad (`r(stage2_l2_norm, viability_stress) = +0.0594` en Tahoe y `-0.0672` en K562).
  3. **Familias terapéuticas (`therapeutic_domain_strata`):** reglas regex deterministas auditables sobre `moa_list` en orden de prioridad (`anti_infective_non_human_target` → `intracellular_oncology_proliferative_epigenetic` [excluyendo explícitamente las etiquetas ambiguas dominadas por antibióticos `protein synthesis inhibitor` y `RNA polymerase inhibitor`] → `neuro_cardiovascular_gpcr_ion_channel` → `other_metabolic_immune_or_unannotated`). En `non_toxic_z_le_2`, `intracellular_oncology_proliferative_epigenetic` alcanza `mAUC=0.6353` (`mR10=0.1160`, **`+0.0558`** vs coseno ingenuo `0.5795`; `+0.0696` en `all`) en `tahoe_solid` y `mAUC=0.6110` (`+0.0355`) en `k562_aligned`, frente a `0.5323`/`0.5451` en receptores neuro/cardiovasculares; en `anti_infective_non_human_target` (`mAUC=0.6423` vs coseno ingenuo `0.6413`, `+0.0010`, `mR10=0.0560`) se documenta honestamente un sesgo químico previo de SMILES donde Stage 1 `XSum+tau` no aporta ganancia sobre coseno ingenuo.
- **Criterio de validación:** Stage 1 (`XSum`/`XCos` calibrado con $\tau$) debe superar de forma consistente a la línea base de coseno ingenuo sobre el transcriptoma completo en AUROC y Recall@10.

---

### 4.2 Benchmark 2 — Controles Biológicos Positivos Alineados en Linaje (CRISPR $\leftrightarrow$ Fármaco)

Evalúa la capacidad real de búsqueda cruzada *cross-modality* (Modo A) y modulación dirigida (Modo C) sobre relaciones mecanismo-diana establecidas experimentalmente.

#### Panel Principal en `k562_aligned` (10–15 Pares CRISPRi $\leftrightarrow$ Inhibidor)
Todos los genes candidatos deben confirmarse en `kg_sentences.json` y los fármacos en el catálogo filtrado del Broad Hub:

| # | Perturbación CRISPRi (K562) | Inhibidores de control positivo | Vía / Relevancia biológica en K562 |
| :-: | :--- | :--- | :--- |
| 1 | `BCR` | Imatinib, Dasatinib, Nilotinib | Fusión oncogénica conductora $BCR\text{-}ABL1$ en K562 ($Ph^+$) |
| 2 | `ABL1` | Imatinib, Dasatinib, Nilotinib | Quinasa efectora de $BCR\text{-}ABL1$ (`ABL1 = 0.359` basal) |
| 3 | `HDAC1` | Vorinostat, Panobinostat | Remodelación epigenética (`HDAC1 = 1.272` basal) |
| 4 | `HDAC2` | Vorinostat, Panobinostat | Deacetilasa clase I redundante con `HDAC1` |
| 5 | `MTOR` | Everolimus, Sirolimus | Señalización mTORC1 / crecimiento y traducción |
| 6 | `MYC` | JQ1, Birabresib (OTX015) | Supresión transcripcional del eje BET/BRD4–MYC (`MYC = 1.364`) |
| 7 | `HSP90AA1` | Tanespimycin (17-AAG), Luminespib | Chaperona de plegamiento proteico / estabilidad de oncoproteínas |
| 8 | `PSMB5` | Bortezomib, Carfilzomib | Subunidad $\beta 5$ del proteasoma (también control de `viability_stress_score`) |
| 9 | `TOP2A` | Etoposide, Doxorubicin | Topoisomerasa II$\alpha$ / daño replicativo |
| 10 | `AURKB` | Barasertib (AZD1152) | Quinasa mitótica Aurora B |
| 11 | `DHFR` | Methotrexate | Metabolismo de folatos / síntesis de nucleótidos |
| 12 | `RRM1` / `RRM2` | Gemcitabine, Hydroxyurea | Ribonucleótido reductasa |
| 13 | `XPO1` | Selinexor | Exportación nuclear dependiente de exportina-1 |

- **Métricas de evaluación:** Rango percentil del inhibidor canónico frente al catálogo completo, valor de $\tau$-score (objetivo diagnóstico: recuperación en Top 1%–5% y $\tau > +80$ en pares directos de alta señal), y verificación de que el alineamiento `k562_aligned` mejora el rango respecto a la comparación desalineada `k562` CRISPR $\leftrightarrow$ `tahoe_solid`.
- **Comparativa externa cara a cara contra `SigCom LINCS` (`L1000 Consensus 2021`, `S3C`):** Sobre exactamente los mismos 14 genes CRISPR y 20 inhibidores canónicos, se contrasta `PhenoCel` (`k562_aligned`) frente a las firmas experimentales consenso `l1000_mean_xpr` (`7,502` genes) $\to$ `l1000_mean_cp` (`33,608` compuestos únicos) mediante `POST /data-api/api/v1/enrich/ranktwosided` (`follow_redirects=True`, `limit=40000`, simetría `top_150` y sensibilidad `top_250`). Emparejando compuestos mediante biyección estricta 1:1 apoyada en `LINCS2020/compoundinfo_beta.txt` (`InChIKey-27` > nombre exacto/alias > sinónimos > `BRD-K` > `InChIKey-14` no reclamado, **`K = 1,870`** moléculas únicas con `20/20` inhibidores cubiertos; `BCR` está ausente en `l1000_mean_xpr` y `l1000_xpr` contiene `0/14` CRISPR en K562):
  - En los 11 ejes independientes sobre `K = 1,870`, `PhenoCel` gana `6/11` ejes frente a `LINCS top_150` (`MTOR`, `PSMB5`, `AURKB`, `HDAC1/2`, `HSP90AA1`, `BCR-ABL1`; `5–5–1` frente a `top_250`, Wilcoxon `p = 0.4746 / 0.4609`) con mejor percentil medio (`15.38%` vs `17.16%`/`18.15%`), mientras el L1000 experimental domina en `MRR_best` (`0.2700`/`0.3163` vs `0.1430`) y mediana (`61.0`/`39.0` vs `154.0`) impulsado por `RRM1/2`, `XPO1`, `TOP2A`, `DHFR` y `MYC`. Operativamente, PhenoCel responde offline en `10.92 ms` P50 (`~62×` más rápido que `676.2 ms` P50 HTTP de `SigCom LINCS` con `limit=25`/cola) y admite moléculas inéditas *zero-shot*.

#### *Smoke Test* de Tumor Sólido en `tahoe_solid`
- **`EGFR` (`0.895` basal en `tahoe` vs `0.000` en `k562`):** Verificar que inhibidores de EGFR (p. ej., Osimertinib, Gefitinib, Erlotinib) modulan coherentemente efectores downstream de MAPK/PI3K en `tahoe_solid` y fallan/se atenúan como control negativo de linaje en K562.
- **`GPNMB` (Modo C en tumor sólido):** Comprobar el comportamiento de `target_specificity_score` y estabilidad de predicción para la modulación dirigida de `GPNMB`, documentando explícitamente la sensibilidad respecto a su baja expresión basal promedio en `controls_sample.json` (`0.001`) frente a subcélulas o perfiles tumorales sólidos con expresión elevada de `GPNMB`.

---

### 4.3 Benchmark 3 — Degradación por Cuantización (`bf16` vs `8-bit` vs `4-bit NF4`)

#### Restricción Arquitectónica de Cuantización
En `Gemma4ForCausalLM`, los ~19.881 genes HGNC residen en tablas masivas de *Per-Layer Embeddings* (`vocab_size = 282240`, `vocab_size_per_layer_input = 282240`, `tie_word_embeddings = true`). Cuantizar los embeddings corrompe las representaciones token-a-gen. Por consiguiente, **todas las configuraciones cuantizadas evaluadas (`8-bit` y `4-bit NF4`) deben mantener explícitamente en `bfloat16` las capas de embeddings (entrada, PLE y cabezal de salida ligado)**, cuantizando únicamente las proyecciones lineales de los bloques transformadores.

#### Prohibición Metodológica Explícita (Estándar 2026)
De acuerdo con los hallazgos de Ahlmann-Eltze et al. (*Nature Methods*, 2025) y el marco de evaluación del *Virtual Cell Challenge* (Arc Institute), **queda estrictamente prohibido reportar la correlación de Pearson global sobre la expresión absoluta $\operatorname{Pearson}(\hat{\mathbf{y}}, \mathbf{y})$ como métrica principal**. Debido a que la estructura basal de expresión explica $>90\%$ de la varianza entre genes, un modelo degradado que simplemente devuelve la media o el perfil control obtiene un Pearson absoluto $> 0.95$, enmascarando la pérdida total de sensibilidad perturbacional.

#### Métricas Obligatorias del Benchmark de Cuantización
Sobre un panel estratificado de perturbaciones $\mathcal{P}$ (moléculas pequeñas de distintos MoA y knockdowns CRISPR), se comparan los perfiles cuantizados (`8-bit`, `4-bit NF4`) frente a la referencia exacta en `bfloat16` —y siempre contra el **techo de reproducibilidad estocástica `bf16` vs `bf16`** (dos corridas independientes a `temperature = 0.7`) para separar degradación real de varianza natural de muestreo:

1. **PDS (*Perturbation Discrimination Score* — Virtual Cell Challenge / Ahlmann-Eltze et al.):**
   Evalúa si el vector diferencial predicho por el modelo cuantizado $\hat{\boldsymbol{\delta}}_p^{(q)}$ discrimina específicamente su perturbación $p$ frente a las restantes perturbaciones $p' \in \mathcal{P}$ en el espacio de referencia `bf16`:
   $$\operatorname{PDS}(p) = 1 - \frac{\operatorname{rank}_{p' \in \mathcal{P}}\!\left(d\!\left(\hat{\boldsymbol{\delta}}_p^{(q)},\; \hat{\boldsymbol{\delta}}_{p'}^{(\text{bf16})}\right)\right) - 1}{|\mathcal{P}| - 1} \in [0, 1]$$
   donde $d(\cdot, \cdot)$ es la distancia sobre el cambio diferencial (distancia $L_1$ o distancia coseno $1 - \cos$), $\operatorname{PDS} = 1.0$ denota discriminación exacta y $0.5$ equivale al azar. En la implementación verificada (`S3B`), el PDS primario se evalúa **intra-estrato** (`tahoe_solid`, `k562_drugs`, `k562_crispr`) sobre el residuo perturbacional específico $\boldsymbol{\delta}_{\text{res}} = \hat{\mathbf{y}} - \mathbf{b}_{\text{global}}$ (descontaminado de `mean_delta_global`), garantizando que un modelo colapsado a residuo nulo marque exactamente $\operatorname{PDS} = 0.5000$ (frente a $\approx 0.673$ si se mezclan contextos/modalidades sin descontar el desplazamiento medio global).

2. **DES (*Differential Expression Score*), $\Delta$-Pearson y $\Delta$-Spearman sobre $\widehat{\text{LFC}}$:**
   - Correlación de Pearson y Spearman calculadas **exclusivamente sobre el vector de cambio diferencial** $\widehat{\text{LFC}} = \hat{\mathbf{y}} - \mathbf{c}$ (tanto sobre el genoma completo de deltas como sobre los DEGs activos de referencia).
   - **DES:** Fracción de recuperación / solapamiento direccional de los genes diferencialmente expresados respecto a la referencia `bf16` (y frente a datos experimentales cuando estén disponibles).

3. **Fidelidad Ordinal de Stage 1 — Top-50 Jaccard Firmado y RBO (*Rank-Biased Overlap*):**
   Sea $A_{50}^{\pm}$ el conjunto de los primeros 50 tokens firmados (`+GENE` / `-GENE`) generados en `bf16` y $B_{50}^{\pm}$ los generados por el modelo cuantizado:
   - **Jaccard firmado en Top-50:**
     $$J_{50}^{\pm}(A, B) = \frac{\left|A_{50}^{\pm} \cap B_{50}^{\pm}\right|}{\left|A_{50}^{\pm} \cup B_{50}^{\pm}\right|} \in [0, 1]$$
   - **RBO (*Rank-Biased Overlap*, Webber et al., *ACM TOIS* 2010)** con parámetro de persistencia $p = 0.9$ (ponderando fuertemente la cabeza del ranking hasta profundidad $D = 50$):
     $$\operatorname{RBO}_p(A, B) = (1 - p) \sum_{d=1}^{D} p^{d-1} \frac{\left|A_{1:d}^{\pm} \cap B_{1:d}^{\pm}\right|}{d}$$

Una configuración cuantizada solo se declarará recomendada si su pérdida relativa en PDS, $\Delta$-Spearman y $\operatorname{RBO}_{0.9}$ permanece acotada respecto al techo estocástico `bf16` vs `bf16`.

---

### 4.4 Benchmark 4 — Validación Cuantitativa de Modo B (*Disease Signature Reversal*, $\tau < 0$) sobre Firmas Humanas Reales (`CREEDS / GEO`) y Comparativa vs `SigCom LINCS` (`S3C`)

Evalúa la capacidad de **Modo B** (`DualSpaceScorer.search(..., direction="reverse")`) para priorizar fármacos clínicamente activos a partir de firmas transcriptómicas reales de tumores humanos frente a tejido normal, comparando en igualdad de condiciones **PhenoCel** (sin filtro y con guardrails Szalai), **líneas base internas ingenuas** (coseno completo Stage 2 invertido) y **`SigCom LINCS`** (`l1000_mean_cp`, rama `reversers`).

#### Selección Pre-Registrada de 7 Cohortes Humanas Reales (`CREEDS`) y Ground Truth Objetivo (`Open Targets 26.09`)
- **Fuente de firmas (`CREEDS disease_signatures-v1.0.json`, Wang et al., *Nature Communications* 2016, CC-BY 4.0):** Se emplean exclusivamente los vectores cuantitativos de *Characteristic Direction* (`CD`, orden estricto por `|CD|` descendente, evitando el orden de conjunto arbitrario de los archivos GMT de Enrichr). Regla determinista uniforme: `organism == "human"`, contraste primario **tejido tumoral vs tejido normal/control** (excluyendo líneas celulares, leucocitos periféricos en tumores sólidos o cohortes con `n_ctrl < 4`, p. ej. `GSE38424`, `GSE6887`, `GSE14943` y `GSE15824`), `DOID` explícito, `min(n_ctrl, n_pert) >= 4`, `|up_in_context| >= 150` y `|down_in_context| >= 150`, eligiendo la cohorte con mayor `n_ctrl + n_pert`:
  - **5 tumores sólidos en `tahoe_solid`:** Carcinoma Hepatocelular (`dz:663`, `GSE39791`, `72/72`, `MONDO_0007256`), Adenocarcinoma Colorrectal (`dz:595`, `GSE24514`, `15/34`, `MONDO_0005575`), Cáncer de Mama (`dz:1071`, `GSE61304`, `4/57`, `MONDO_0007254`), NSCLC (`dz:734`, `GSE51852`, `4/28`, `MONDO_0005233`) y Melanoma (`dz:117`, `GSE3189`, `7/45`, `MONDO_0005105`).
  - **2 leucemias mieloides en `k562_aligned`:** Leucemia Mieloide Crónica (`dz:403`, `GSE11889`, `20/27`, `MONDO_0011996`) y Leucemia Mieloide Aguda (`dz:783`, `GSE9476`, `10/19`, `MONDO_0018874`).
- **Ground truth farmacológico no circular (`Open Targets GraphQL v4`, `26.09`, `Disease.drugAndClinicalCandidates`):** Restringido a `drugType == "Small molecule"` con emparejamiento exacto normalizado priorizando el nombre primario (exacto o sin sufijo final de contra-ión/sal) antes de sinónimos —evitando colisiones de sinónimos ChEMBL como `DAUNORUBICIN HYDROCHLORIDE`— y lista de bloqueo de contra-iones/sales (sin subcadenas difusas), evaluando dos niveles clínicos: `APPROVAL` (aprobados para la indicación) y `APPROVAL + PHASE_3` (consolidado en `benchmarks/s3c_mode_b_cohorts_v0.1.json` junto al desglose completo `Small molecule` vs `Antibody`/biológicos).

#### Contrato de Equidad Matemática y Auditoría Diferencial de Citotoxicidad
1. **Métricas de permutación completa (`AUROC`, `best_rank`, `median_rank`, `median_percentile`):** Evaluadas con `strict_sign=False` sobre el universo fijo completo (`K = 1,870` en `shared_drug_universe` o catálogo nativo). En las variantes con guardrail Szalai (`Z <= 3.0` y `Z <= 2.0`), los compuestos marcados **nunca se eliminan del denominador** ni reducen `|P|`: se relegan a un segundo escalón al final de la permutación `(is_flagged_toxic, tau, raw, row_idx)` para comparar exactamente las mismas `1,870` moléculas y los mismos positivos que `SigCom LINCS`.
2. **Métricas de lista corta accionable (`Hit@25`, `Hit@50`, `Recall@25`, `Recall@50` y auditoría Top-25):** Evaluadas sobre la lista real devuelta con `strict_sign=True` (`tau < 0` en PhenoCel; `z-sum < 0` en `SigCom LINCS`) + filtro Szalai cuando corresponde, manteniendo el denominador de `Recall@K` fijo en el total `|P|`.
3. **Resultados medidos (`benchmarks/results_v0.1.json`, `K = 1,870`, `all_7_cohorts`, `APPROVAL`):**
   - `PhenoCel` (`stage1_xsum_n150` sin filtro) supera a la línea base de coseno ingenuo invertido (`AUC=0.5493` vs `0.4942`, `Hit@25=57.1%` vs `28.6%`, `Hit@50=71.4%` vs `42.9%`, `R@50=0.1062` vs `0.0327`) y supera a `SigCom LINCS` en recuperación accionable de lista corta (`Hit@25=57.1%` vs `28.6%` [`top_150`] / `42.9%` [`full`]; `Hit@50=71.4%` vs `57.1%`/`42.9%`; `R@50=0.1062` vs `0.0958`/`0.0972`; en `phase3_plus`, `Hit@50=100.0%` [`7/7`] vs `71.4%` [`5/7`]) y en leucemias mieloides (`k562_aligned` `AUC=0.6593` vs `0.6168–0.6227`, destacando `AML` `AUC=0.7192`, mejor rango `#8`). Por su parte, `SigCom LINCS` logra mayor `AUROC` global (`0.5726`/`0.5699` vs `0.5493`) impulsado por tumores sólidos (`0.5549`/`0.5488` vs `0.5053`). En catálogo nativo (`2,763` vs `33,608`), PhenoCel alcanza **`3.0×`** mayor `R@50` clínico (`0.0535` vs `0.0179`, `Hit@50=57.1%` vs `14.3%`).
   - **Auditoría diferencial de confusión citotóxica en Top-25 (`all_7_cohorts`):** Evaluando ambos motores sobre la escala intrínseca compartida de PhenoCel a `0.5 uM` (`viability_stress_score` y `promiscuity_score`, donde `0.0%` bajo `Z <= 2.0` se cumple por construcción del filtro), los Top-25 reversores de `SigCom LINCS` (perfilados históricamente a `10 uM`) acumulan **`20.6%–21.1%`** de compuestos con alerta Szalai `Z > 2.0` (**`18.9%–19.4%` no indicados** para la enfermedad; `24.0%–24.8%` en tumores sólidos, `meanZ = +0.44..+0.52`, `meanProm = 0.039–0.048`), frente a **`8.0%`** (`6.9%` no indicados, `meanZ = -0.64`, `meanProm = 0.006`) en PhenoCel sin filtro, **`4.0%`** (`0.0%` `Z > 3.0`, `3.4%` no indicados) con `exclude_high_toxicity=True` y **`0.0%`** con `Z <= 2.0`, conservando `Hit@50=71.4%` (`APPROVAL`) y `100.0%` (`phase3_plus`). En la anotación externa independiente del Broad Hub (`frac_cytotoxic_moa`), ambas plataformas muestran tasas bajas comparables (`3.4%` en PhenoCel frente a `2.9%` en `LINCS full` y `5.1%` en `LINCS top_150`; en tumores sólidos, `1.6%` en PhenoCel frente a `3.2%–5.6%` en `SigCom LINCS`).

---

## 5. Limitaciones Científicas y Parámetros Pendientes de Calibración Empírica

### 5.1 Limitaciones Científicas Intrínsecas

1. **Techo de señal biológica recuperada (~49%):** En la validación oficial de `google/cellgemma-e4b` sobre 32 particiones *held-out*, el modelo recupera aproximadamente el **49% de la señal biológica alcanzable** (frente al 33% del *mean-shift baseline* y al 31% del mejor modelo amplio previo). Aunque constituye un avance sustancial, aproximadamente la mitad de la varianza biológica perturbacional sigue sin capturarse *in silico*. PhenoCel es exclusivamente una herramienta de generación y priorización de hipótesis preclínicas; **no es apto para diagnóstico ni uso clínico** y requiere validación experimental en laboratorio húmedo.
2. **Caída de precisión en perturbaciones y contextos no vistos:** En `tahoe`, el Pearson $\Delta$ desciende de `0.76 ± 0.01` (*Unseen Pert./Cell*) a `0.56 ± 0.02` en *Unseen Perturbation* y `0.56 ± 0.01` en *Unseen Mechanism*, y en CRISPRi K562 (`nadig/replogle`) el Pearson $\Delta$ es `0.45 ± 0.02`. Compuestos con andamiajes químicos alejados del dominio de entrenamiento o genes con anotaciones pobres en `kg_sentences.json` conllevan mayor incertidumbre.
3. **Dependencia del contexto celular y ausencia de microambiente:** Las respuestas predichas en `k562_aligned` o `tahoe_solid` reflejan líneas celulares tumorales monocultivo; no modelan heterogeneidad clonal *in vivo*, microambiente inmune, señalización paracrina ni tejidos primarios sanos.
4. **Ceguera farmacocinética y bioquímica directa:** CellGemma procesa estructura química (SMILES) y concentración nominal *in vitro*, pero desconoce biodisponibilidad oral, metabolismo hepático, toxicidad orgánica, permeabilidad de membrana o constantes directas de afinidad ($K_d$, $\text{IC}_{50}$).
5. **No transferibilidad de decodificadores Stage 2:** Cada `ExpressionDecoder` está calibrado para la escala de normalización y plataforma de su dataset original. La reconstrucción cuantitativa sobre ensayos externos con distinta normalización exige el Espacio Primario ordinal o el reentrenamiento de un decodificador específico.

---

### 5.2 Parámetros Calibrados Empíricamente (Puertas de Decisión Cerradas en S1B–S3B)

Con el fin de evitar hiperparámetros arbitrarios no verificados, las siguientes decisiones científicas se resolvieron mediante experimentos empíricos reproducibles registrados en [`SESSION_LOG.md`](./SESSION_LOG.md) y `benchmarks/results_v0.1.json`:

| Parámetro / Decisión científica | Opciones evaluadas | Valor cerrado y evidencia empírica (`SESSION_LOG.md`) |
| :--- | :--- | :--- |
| **Número óptimo de repeticiones ($N$) y tope `max_new_tokens`** | $N \in \{1, 3, 5, 10\}$; límite práctico vs `8192` | **`CLOSED (Gate 3, S1B)`:** **`n_repeats = 5`** (`w_bar Pearson = 0.960` inc / `0.846` disjunto `5v5`; `n = 3` cae a `0.825 < 0.85` disjunto) y **`max_new_tokens = 4096`** (`Top-50 RBO_0.9 = 0.9945`, `Top-150 Jaccard = 0.9911`, recortando el 56.7% de bucles tardíos hasta `8192`). |
| **Concentración estándar y rama química óptima en `k562_aligned`** | `0.5 uM` vs `1.0 uM`; `tahoe` renormalizado (`12142.0 -> 1543.0` UMIs) vs `sciplex` | **`CLOSED (Gate 2, S1B)`:** **`tahoe_renorm @ 0.5 uM`** (`18,127` genes compartidos, `99.87%` masa UMI, `100/100` invariancia ordinal `Source:`, `MRR_4_queries = 0.3958`, `distractor_mean_z = 0.909`; en S3B la ablación desalineada `k562` ↔ `tahoe_solid` colapsa `17.2×` en MRR, `p = 0.0247`). |
| **Tamaño definitivo del catálogo curado y defaults de scoring/guardrails** | Broad Hub (`Launched + Phase 3` + anclas) y OpenTargets `MONDO_0004992` ∩ `kg_sentences.json`; `top_n`, umbrales Szalai/promiscuidad | **`CLOSED (Gate 4, S2A & Calibración S3B)`:** **`2,763` fármacos** (`2,759 core_clinical` + `4 benchmark_anchor`) y **`428` genes CRISPRi** (`100%` controles positivos); confirmados `DEFAULT_TOP_N = 150`, `DEFAULT_RANK_METRIC = "stage1_xsum"`, `STRESS_ALERT_Z = 2.0`, `STRESS_HIGH_Z = 3.0` (`FPR < 5%`) y `PROMISCUITY_ALERT_THRESHOLD = 0.15`. |
| **Cuantización local segura para inferencia en GPU de consumo** | `bf16` vs `8-bit` vs `4-bit NF4` (manteniendo `lm_head`, embeddings y 85 proyecciones PLE en `bf16`) | **`CLOSED (Gate 5, S3B)`:** **`nf4`** (`9.02 GB`, `1.15×` vs `bf16`, `99.36%` techo PDS `L1`, `93.73%` RBO global) como default local en moléculas pequeñas con `precision_warning`; **`int8`** (`10.78 GB`, `99.79%` techo RBO, `greedy ABL1 RBO = 0.848` vs `0.254` en `nf4`) para alta fidelidad local en CRISPRi; **`bf16`** (`14.40 GB`) como referencia. |

---

## 6. Referencias Científicas

1. **Google DeepMind (2026).** *CellGemma (`google/cellgemma-e4b`) Model Card & Technical Documentation.* Hugging Face (`google/cellgemma-e4b`, Apache 2.0).
2. **Subramanian, A. et al. (2017).** *A Next Generation Connectivity Map: L1000 Platform and the First 1,000,000 Profiles.* **Cell**, 171(6), 1437–1452. *(Marco de conectividad y calibración empírica del $\tau$-score).*
3. **Cheng, J. et al. (2014).** *Systematic evaluation of connectivity map for disease indications.* **BMC Bioinformatics**, 15, 294. *(Formulación original de `XSum` y `XCos`).*
4. **Yang, C. et al. (2022).** *A benchmark study of computational drug repositioning methods using transcriptomic signatures.* **eLife**, 11, e71880. *(Superioridad empírica de `XSum` sobre Top-$N$ en reversión de enfermedad).*
5. **Zhang, Z. et al. (2024).** *Systematic benchmarking of signature matching methods for perturbation transcriptomics.* **Bioinformatics**. *(Evaluación comparativa de `XSum`, `XCos` y métricas de conectividad).*
6. **Szalai, B. et al. (2019).** *Signatures of cell death and proliferation in perturbation transcriptomics data—from confounding factor to effective prediction.* **Nucleic Acids Research**, 47(19), 10010–10026. *(Firma de confusión de viabilidad y citotoxicidad).*
7. **Corsello, S. M. et al. (2017).** *The Drug Repurposing Hub: a next-generation drug library and information resource.* **Nature Medicine**, 23(4), 405–408. *(Catálogo anotado de MoA para Benchmark 1).*
8. **Tahoe-100M Consortium.** *Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Drug Response.* **Cell**. *(Efecto dosis-respuesta y generalización entre líneas celulares).*
9. **Ahlmann-Eltze, C., Huber, W. & Anders, S. (2025).** *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.* **Nature Methods**. *(Crítica metodológica al Pearson global absoluto y necesidad de métricas sobre deltas).*
10. **Arc Institute.** *Virtual Cell Challenge (VCC) Evaluation Protocol.* *(Definición de PDS —Perturbation Discrimination Score— y DES —Differential Expression Score).*
11. **Webber, W., Moffat, A. & Zobel, J. (2010).** *A similarity measure for indefinite rankings.* **ACM Transactions on Information Systems (TOIS)**, 28(4), 1–38. *(Formulación de Rank-Biased Overlap, RBO).*
12. **Wang, Z. et al. (2016).** *Extraction and analysis of signatures from the Gene Expression Omnibus by the crowd.* **Nature Communications**, 7, 12846. *(Base de firmas humanas GEO `CREEDS`, CC-BY 4.0, usada en Benchmark 4 Modo B).*
13. **Evangelista, J. E. et al. (2022).** *SigCom LINCS: data and metadata search engine for a million gene expression signatures.* **Nucleic Acids Research**, 50(W1), W697–W709. *(Referencia externa `L1000 Consensus 2021` en Benchmarks 2 y 4).*
14. **Ochoa, D. et al. (2023).** *The next-generation Open Targets Platform: reimagined, redesigned, rebuilt.* **Nucleic Acids Research**, 51(D1), D1353–D1359. *(Fuente clínica objetiva `drugAndClinicalCandidates` `26.09` en Benchmark 4).*
