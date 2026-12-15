# Metodología Científica, Matemática de Conectividad y Protocolo de Validación — PhenoCel (`v0.2`)

> **Alcance y fronteras documentales:** Fuente de verdad bioinformática y estadística de **PhenoCel `v0.2`** (*Experimental-First, Virtual-Cell-Extended*; la versión original centrada en `v0.1` se conserva en el tag git `v0.1.0` / `acd7ff3`).
> - ADRs de redirección y evidencia Gates `A–E`: [`DESIGN_DECISIONS_v0.2.md`](./DESIGN_DECISIONS_v0.2.md)
> - Producto, modos A/B/C, recetas `BioMCP`/`AlphaFold Kinome` y guardrails UX: [`FUNCTIONAL_SPEC.md`](./FUNCTIONAL_SPEC.md)
> - Formato Pack v2, DAG de módulos, esquemas Pydantic y MCP v2: [`ARCHITECTURE.md`](./ARCHITECTURE.md)
> - Plan de sesiones `V2-S0`–`V2-S8` y Puertas Empíricas: [`DEVELOPMENT_PLAN.md`](./DEVELOPMENT_PLAN.md)

---

## 1. Fundamento Experimental de Genoma Completo (*Experimental-First*)

### 1.1 Evidencia Empírica contra el Atajo 2k-HVG y contra Sustituir Datos Reales con *Virtual Cells*

Los benchmarks `v0.1` y los Gates `A–E` establecieron tres hechos experimentales que gobiernan la metodología de `v0.2`:

1. **Límite estructural de *Virtual Cells* frente a experimentos reales:** En `v0.1.0`, precomputar `2,763` fármacos clínicos con `google/cellgemma-e4b` (~49% señal biológica) dejó la reversión en 5 tumores sólidos al nivel del azar (`AUROC=0.5053`, `ABL1 -> #1 octinoxate`, `Melanoma -> 4 corticoides tópicos`), en línea con el estado del arte de *Virtual Cell Challenge 2026* (`0.440` máximo sobre `1.0`). Por ello, en `v0.2` los datos experimentales reales (`EvidenceTier="experimental_direct"`) son siempre la fuente primaria.
2. **Por qué `cell_eval` (2k HVGs) es insuficiente y `v0.2` exige genoma completo (`pdex`/`PyDESeq2` `log2FC`):** Gate E demostró que `tahoebio/tahoe-de-rhaister/cell_eval` (`0.995 GB`, `2,000` HVGs):
   - Pierde el **`78.15%`** de los genes de firmas humanas `CREEDS` sólidas (solo `21.85%` de cobertura), **`9/10`** genes del panel Szalai y **`5/8`** genes de prueba Modo C.
   - Sufre heteroscedasticidad severa en sus deltas lineales `mean(treated) - mean(control)`: la dispersión `delta_mad` por gen correlaciona con la expresión basal DMSO con **Spearman `ρ = 0.9830`** (`delta_std ρ = 0.9709`), obligando a normalización doble (`col_then_row_zscore`) incluso dentro del propio atlas.
   - En contraste, las tablas de genoma completo de Tahoe-100M (`pdex` `~40.6 GB` o `PyDESeq2` `~88.9 GB`, `log2FC` + estadísticos) cubren el **`93.95%`** de `CREEDS`, **`10/10`** Szalai y **`8/8`** Modo C. PhenoCel ejecuta el ETL una sola vez en CPU y distribuye packs modulares compactos (`150–450 MB` en `mmap`).
3. **Resolución de amplitud y compatibilidad DE estándar:**
   - **Profundidad comercial limpia:** `Tahoe-100M` (`CC0-1.0`, `379` fármacos × `50` líneas sólidas × `3` dosis `0.05/0.5/5.0 uM` × genoma completo), `Replogle 2022` (`CC-BY-4.0`, `K562_essential` `2,057×8,561` + `rpe1` `2,393×8,748`, sanitizando y auditando las `253` entradas `+inf` en `ATF3`/`CCL2` de `rpe1`), y `EmeraldBay` (`CC-BY-4.0`, `52` líneas × `91` tratamientos + combinaciones + viabilidad real a 5 días).
   - **Amplitud experimental local y BYO:** `phenocel pack import lincs` (compilación local desde GEO `GSE92742`/`GSE70138`, `33K+` compuestos, `local_import_only`) y `phenocel pack build` (ingesta de tablas DE sin umbral compatibles con **`ArcInstitute/cell-eval2`**).

---

## 2. La Regla de Tara: Matemática de `not_measured` vs. `0.0`

Inspirada en el contrato de datos `public-tool-contract.md` de `Tara` y en la auditoría `V2-G1` (WARN #2), PhenoCel impone como invariante matemático estricto que **un dato no medido (`not_measured`) jamás equivale a `0.0` (cambio biológico nulo medido)**.

### 2.1 Representación y Máscaras de Observación

Sea un pack con $M$ perturbaciones y vocabulario de $G$ genes. Para cada capa numérica $\mathbf{X} \in (\mathbb{R} \cup \{\text{NaN}\})^{M \times G}$, se define la máscara de observación booleana:

$$\mathcal{M}_{k,g} = \mathbb{I}\!\left(\text{el gen } g \text{ fue medido de forma válida y finita en la perturbación } k\right) \in \{0, 1\}$$

- En matrices `float16`/`float32` en disco (`mmap`), los elementos con $\mathcal{M}_{k,g} = 0$ se almacenan como `NaN` (o con bitmask auxiliar `measured_mask.npz` cuando la capa requiera compresión adicional), **nunca como `0.0`**.
- **Regla de sanitización en ingesta (`Replogle rpe1` y ETL general):** los valores no finitos (`±inf`, `NaN`) en datasets experimentales de origen se reclasifican explícitamente a `not_measured` (`NaN` + conteo auditado en `manifest.json`), **nunca** silenciosamente a `0.0` salvo que exista evidencia de que el origen representaba censura exacta a cero.
- **Consultas externas parciales (`lfc_query` / tablas `DESeq2` / `.h5ad`):** si la firma de consulta contiene solo un subconjunto $\mathcal{G}_q \subset \mathcal{G}$ (p. ej., 978 genes L1000 o un panel dirigido), los genes $g \notin \mathcal{G}_q$ son `not_measured` ($\mathcal{M}_{q,g} = 0$) y **NO** se rellenan con `0.0` al calcular medianas, MAD o normas de la consulta (corrigiendo el relleno a `0.0` heredado de `v0.1` en `Stage 2`).

### 2.2 Operadores Enmascarados por Dominio

1. **Intersección medida en scoring:** para toda pareja consulta–candidato $(q, k)$, la puntuación se evalúa exclusivamente sobre el soporte conjunto observado:
   $$\mathcal{I}(q, k) = \{g \in \mathcal{G} : \mathcal{M}_{q,g} = 1 \land \mathcal{M}_{k,g} = 1\}$$
   reportando siempre `n_genes_measured = |\mathcal{I}(q, k)|`, `query_coverage = |\mathcal{I}(q, k)| / |\mathcal{G}_q|` y la lista `not_measured_genes`.
2. **Consenso multi-línea celular:** para un fármaco/dosis $k$ medido en un subconjunto de líneas celulares $\mathcal{L}_k \subseteq \mathcal{L}$ (p. ej., un órgano con $L_{\text{órgano}}$ líneas donde un compuesto solo fue ensayado en $|\mathcal{L}_k|$ de ellas), el denominador del consenso es estrictamente **`n_lines_measured` $= |\mathcal{L}_k|$**, nunca el total global $|\mathcal{L}|$. Si $|\mathcal{L}_k| = 0$, el fármaco queda enmascarado como `not_measured` (`n_universe_covered` explícito en diagnósticos; nunca rellenado con `0.0` ni sustituido por otro órgano sin orden del usuario).
3. **Expresión basal en Modo C:** cada gen diana reporta `basal_status ∈ {"measured", "not_measured"}`. Un gen con `basal_status = "measured"` y `basal_mean_expr = 0.0` (p. ej., `EGFR` en K562) indica ausencia biológica real de expresión en ese linaje; `basal_status = "not_measured"` indica falta de cobertura del ensayo/pack.
4. **Capas fenotípicas (Viabilidad `EmeraldBay`/`DepMap PRISM`):** si un compuesto no figura en el ensayo de viabilidad, su campo es `viability_status = "not_measured"` (`value = None`), activando de forma transparente el *fallback* al proxy transcripcional Szalai.

---

## 3. Scoring Cuantitativo, Consenso Multi-Línea, Calibración $\tau$/FDR y Diversidad

> **Compuerta empírica obligatoria (`V2-Gate-F`, sesión `V2-S0`, `$0` CPU):** Las variantes exactas de ponderación, normalización (`log2FC` directo vs `col_then_row_zscore` sobre genoma completo `pdex`/`PyDESeq2`) y combinación gen + vía funcional se comparan empíricamente en `V2-Gate-F` antes de congelar los hiperparámetros por defecto en `V2-S4`.

### 3.1 Scoring Cuantitativo Continuo Ponderado (Respetando Magnitudes de la Consulta)

En `v0.1`, `stage1_xsum` descartaba las magnitudes reales de la consulta (`sub_csc @ s_signs` binarizado a `±1`). En `v0.2`, dada una firma de consulta $\mathbf{q}$ con pesos continuos $q_g$ (derivados de `log2FC`, estadístico `t`/`Wald`, o pesos de rango recíproco $\pm 1/\log_2(r+1)$ cuando el usuario aporta listas discretas sin pesos), se restringe a los Top-$N$ genes extremos por polaridad dentro del soporte medido $\mathcal{I}(q, k)$:
- $U_q(k)$: hasta $N$ genes con mayor $q_g > 0$ en $\mathcal{I}(q, k)$.
- $D_q(k)$: hasta $N$ genes con menor $q_g < 0$ en $\mathcal{I}(q, k)$.
- $S_q(k) = U_q(k) \cup D_q(k)$.

Sobre los vectores estandarizados robustos de referencia $\mathbf{r}_k$ (calculados únicamente sobre $\mathcal{M}_{k,g} = 1$ con mediana/MAD y jerarquía de *fallback* sin `0.0` fantasma):

1. **`Weighted-XSum` (Conectividad direccional ponderada):**
   $$\operatorname{WXSum}(\mathbf{q}, \mathbf{r}_k) = \frac{\sum_{g \in S_q(k)} \tilde{q}_g \, r_{k,g}}{\sum_{g \in S_q(k)} |\tilde{q}_g| + \epsilon}$$
   donde $\tilde{q}_g = \operatorname{sign}(q_g) \cdot \min(|q_g|, c_{\max})$ recorta extremos patológicos (winsorización robusta al percentil 99) y normaliza por la masa de pesos observados, evitando sesgos por cobertura desigual entre candidatos cuando difiere $|S_q(k)|$.
2. **`Weighted-XCos` (Alineación angular ponderada):**
   $$\operatorname{WXCos}(\mathbf{q}, \mathbf{r}_k) = \frac{\sum_{g \in S_q(k)} \tilde{q}_g \, r_{k,g}}{\sqrt{\sum_{g \in S_q(k)} \tilde{q}_g^2} \cdot \sqrt{\sum_{g \in S_q(k)} r_{k,g}^2} + \epsilon} \in [-1, +1]$$
3. **Spearman $\rho$ sobre $S_q(k)$:** métrica no paramétrica secundaria robusta a transformaciones monótonas *cross-platform* (devuelve `None` si $|S_q(k)| < 2$ o si cualquiera de los dos vectores tiene varianza cero sobre $S_q(k)$ —donde `scipy.stats.spearmanr` emitiría `NaN`— garantizando compatibilidad estricta con `allow_inf_nan=False`).

### 3.2 Consenso Multi-Línea Celular

Cuando un pack contiene múltiples líneas celulares (como las 50 líneas de `Tahoe-100M` o 52 de `EmeraldBay`), en lugar de colapsar ciegamente a una media aritmética vulnerable a una sola línea anómala, PhenoCel evalúa el perfil por línea $\ell \in \mathcal{L}_k$ (o sus estadísticas precomputadas en el pack) y reporta:

- **`n_lines_measured` ($L_k = |\mathcal{L}_k|$):** líneas en las que la perturbación $k$ fue realmente medida.
- **`n_lines_supporting` ($L_k^{\text{sup}}$):** número de líneas en $\mathcal{L}_k$ cuyo puntaje individual tiene el signo terapéutico esperado y supera el umbral por línea (`|tau_line| >= 70` o `p_line < 0.05`, a calibrar en `V2-Gate-F`).
- **`line_support_fraction`:** $L_k^{\text{sup}} / L_k \in [0, 1]$ y **`line_sign_agreement`** (concordancia direccional entre líneas).
- **`consensus_score`:** agregado robusto (mediana o media recortada inter-línea penalizada cuando $L_k$ es pequeño), evitando que un pico aislado en 1/50 líneas domine el ranking.

### 3.3 Calibración Empírica Real ($\tau$-Score), BH-FDR Empírico y Colapso de *Scaffolds*

1. **Calibración $\tau \in [-100, +100]$ sobre matriz empírica real mono-modalidad:**
   - **Prohibido** calibrar contra permutaciones sintéticas aleatorias de genes (violan la co-regulación transcripcional).
   - **Corrección de fondo mixto (`v0.1` `k562_aligned`):** las distribuciones nulas `null_distributions.npz` se construyen estrictamente sobre perturbaciones homogéneas de la misma modalidad/contexto (p. ej., `drugs_only` para rankings de fármacos), eliminando sesgos de composición (en `v0.1`, mezclar CRISPRi + fármacos produjo `|Δtau|` hasta `8.03`).
   - Rejilla de cuantiles refinada en cola `Q = 301` (`method="hazen"`, `|Δtau| < 0.05` en cola $\ge 95\%$).
2. **Valor *p* empírico y Benjamini-Hochberg FDR:**
   Para cada candidato $k$ frente a sus $K_{\text{bg}} - 1$ conexiones reales de fondo $\{|S_{j,k}|\}_{j \neq k}$:
   $$p_{\text{emp}}(q, k) = \frac{1 + \sum_{j \neq k} \mathbb{I}(|S_{j,k}| \ge |s_{q,k}|)}{K_{\text{bg}}}$$
   A partir de $\{p_{\text{emp}}(q, k)\}_{k=1}^{M_{\text{eval}}}$ (solo sobre los $M_{\text{eval}}$ candidatos realmente medidos, Regla de Tara), se computa **`fdr_bh`** mediante corrección Benjamini-Hochberg.
3. **Promiscuidad (`promiscuity_score`):** fracción de conexiones reales fuera de diagonal que superan el percentil 95 global $\theta_{0.95}$ del pack (alerta automática sobre umbral calibrado, referencia `0.15`).
4. **Colapso opcional por *scaffold* químico / MoA:** agrupación determinista por *Bemis-Murcko scaffold* (o *cluster* `ECFP4 Tanimoto >= 0.40` precomputado en el pack, compatible con Gate A) o clase `MoA`, reportando el representante principal más el conteo `cluster_size` y miembros colapsados para impedir listas saturadas por 4 análogos idénticos (p. ej., 4 rapálogos o 4 corticoides tópicos).

---

## 4. Espacio Funcional 100% Offline (`phenocel.functional` — `ULM` y `WMean`)

Para resolver la brecha de plataforma entre **bulk RNA-seq / microarrays de pacientes** y **single-cell perturbacional** —y eliminar la fuga de privacidad por llamadas externas a Enrichr— PhenoCel implementa un motor de actividad de vías y factores de transcripción en **~200 líneas de NumPy/SciPy puros** (sin `decoupler` ni `pandas` en core):

### 4.1 Formulación Matemática (`ULM` y `WMean`)

Dada una matriz de pesos de red biológica $\mathbf{W} \in \mathbb{R}^{G \times P}$ ($P$ vías o regulones) y un perfil diferencial observado $\mathbf{y} \in \mathbb{R}^{|\mathcal{I}|}$ restringido estrictamente a los genes medidos $\mathcal{I}$ (Regla de Tara, exigiendo mínimo de genes observados por vía `n_measured >= min_pathway_genes`, p. ej. `5`, de lo contrario la vía es `not_measured`):

1. **`WMean` (*Weighted Mean* estandarizado por permutación analítica o empírica):**
   $$a_p^{\text{WMean}} = \frac{\sum_{g \in \mathcal{I}} W_{g,p} \, y_g}{\sum_{g \in \mathcal{I}} |W_{g,p}| + \epsilon}$$
2. **`ULM` (*Univariate Linear Model*, equivalente exacto a `decoupleR` ULM):**
   Para cada vía $p$, exige $|\mathcal{I}| \ge 3$, `n_nonzero_measured >= min_pathway_genes` y varianza estrictamente positiva tanto en $\mathbf{y}_{\mathcal{I}}$ como en $\mathbf{W}_{\mathcal{I}, p}$ (al menos un gen medido de fondo fuera de la vía en $\mathcal{I}$; de lo contrario la vía se marca `not_measured` / `None`). Cuando se cumplen, ajusta la regresión lineal univariada $y_g = \beta_0 + \beta_1 W_{g,p} + \varepsilon_g$ sobre $g \in \mathcal{I}$ y toma el estadístico **$t$** de $\beta_1$:
   $$t_p = \frac{r_p \sqrt{|\mathcal{I}| - 2}}{\sqrt{\max(1 - r_p^2,\; \epsilon)}}, \qquad r_p = \operatorname{corr}\!\left(\mathbf{y}_{\mathcal{I}},\; \mathbf{W}_{\mathcal{I}, p}\right)$$
   con valor *p* exacto vía `scipy.stats.t.sf(|t_p|, df = |\mathcal{I}| - 2) * 2` y ajuste BH-FDR.

### 4.2 Higiene de Licencias en Colecciones Funcionales

- **Núcleo `commercial_safe` incluido por defecto:** **`Reactome` (`CC0`)**, **`WikiPathways` (`CC0`)**, **`Gene Ontology Biological Process` (`CC-BY-4.0`)** y **`MSigDB Hallmark` (`CC-BY-4.0`)**.
- **Matrices `PROGENy` y `CollecTRI`:** dado que las distribuciones completas vía OmniPath mezclan fuentes académicas/NC si no se filtran, en `V2-S0` (`V2-Gate-F`) se audita la licencia fuente de cada recurso. Solo un subconjunto 100% verificado como comercial entra en `commercial_safe`; las matrices completas con entradas NC se ofrecen exclusivamente como pack `academic_nc` opt-in.
- **Doble uso:** (a) explicación biológica 100% offline por defecto en `explain_match` (vías revertidas/mimetizadas sin salir a internet); (b) capa opcional `layers/pathway_activity.npy` para matching complementario en espacio de vías (su evaluación cuantitativa frente a espacio génico se mide en `V2-Gate-F`).

---

## 5. Guardrails Biológicos, Modo C Moderado y Abstención Honesta

### 5.1 Viabilidad Experimental Real + Szalai Desglosado e Indicación-Consciente

Gate D2 demostró que `acute_stress_z` y `prolif_arrest_z` son ortogonales (`r = -0.080`), que en `tahoe_solid` `prolif_arrest_z > 3` marca `0/2,763` (`100% NO-OP`), que `szalai_combined` está dominado por `acute_stress_z` (`r = 0.923`), y que excluir `acute_stress_z > 3` por defecto en las 7 cohortes oncológicas recorta el AUROC (`0.5493 -> 0.4931`; en los 5 tumores sólidos: `0.5053 -> 0.4483`) al castigar antineoplásicos aprobados (`24.7%` superan `acute > 3`).

En `v0.2`:
1. **Capa primaria de viabilidad experimental (`phenotype_viability`):** integra datos reales de crecimiento/supervivencia de **`EmeraldBay` (5-day growth, `CC-BY-4.0`)** y **`DepMap/PRISM` (`CC-BY-4.0`)**, separando compuestos **selectivos por *driver*** (alta varianza de sensibilidad entre líneas celulares) de **venenos pan-citotóxicos** (baja viabilidad uniforme en líneas tumorales y no tumorales). Si un compuesto no está ensayado, reporta `viability_status = "not_measured"`.
2. **Proxy transcripcional Szalai desglosado (`10` genes verificados):** se calcula siempre desacoplado en **`acute_stress_z`** (ISR/UPR/apoptosis: `DDIT3`, `ATF3`, `ATF4`, `CDKN1A`, `GADD45A`, `HSPA1A`) y **`prolif_arrest_z`** (proliferación $S/G_2/M$: `MKI67`, `TOP2A`, `CDK1`, `BIRC5`), estandarizado exclusivamente sobre `small_molecule` dentro de cada pack (y sirviendo de *fallback* cuando la viabilidad experimental es `not_measured`).
3. **Política por indicación (`indication_context`):**
   - `oncology`: **nunca** excluye silenciosamente citotóxicos; muestra viabilidad + `acute_stress_z` + `prolif_arrest_z` + badge de selectividad vs pan-toxicidad, con filtro estrictamente opt-in.
   - `non_oncology`: activa alertas reforzadas de pérdida de viabilidad / `acute_stress_z > 2.0` y ofrece exclusión recomendada de pan-citotóxicos.
   - `unspecified`: expone alertas desglosadas completas sin filtrado silencioso.

### 5.2 Modo C Moderado (`target_specificity_score`) y Límite Mecanicista

Validado en Gate D1 (`benchmarks/v2_gates_a_d_e.json`), el puntaje de especificidad de diana para un conjunto $T$ con direcciones deseadas $\sigma_g \in \{+1, -1\}$ elimina la singularidad de compuestos inertes mediante *shrinkage* tipo SAM/limma:

$$\text{target\_signal}(k, T) = \frac{1}{|T_{\text{meas}}(k)|} \sum_{g \in T_{\text{meas}}(k)} \sigma_g \, r_{k,g}$$

$$\text{target\_specificity\_score}(k, T) = \frac{\text{target\_signal}(k, T)}{\text{RMS}_{\text{off}}(k, T) + s_0}$$

donde:
- $s_0 = \operatorname{mediana}_{j}(\text{RMS}_{\text{off}}(j))$ (estabilizador de varianza: `0.0161` en `tahoe_solid`, `0.0204` en `k562_aligned`, calculado empíricamente por cada Pack v2).
- **Suelo mínimo de efecto (`delta_min = 0.05` por defecto):** candidatos con $|\text{target\_signal}| < \delta_{\min}$ no son elegibles para encabezar el ranking.
- **Guarda de signo (`stage1_sign_guard = "no_contradiction"`):** aplicable en packs que disponen de capa Stage 1 (eliminando contradicciones como `GPNMB:up` con `LFC = +0.016` y `s1_weight = -0.021`).
- **Basal `float16` embebido + Regla de Tara:** todo Pack v2 embebe `basal_expr.npz` (`42–52 KB`), reportando `basal_status` (`measured` vs `not_measured`), `basal_mean_expr` y `basal_expressed_frac`.
- **Aviso mecanicista obligatorio (Gate D1):** los `20` inhibidores canónicos de EGFR en Broad Hub obtuvieron `AUROC = 0.5183` (`erlotinib #248`, `osimertinib #702`, `gefitinib #1874`) en Modo C `EGFR:down`. Toda salida Modo C DEBE declarar explícitamente que **modular el mRNA de un único gen no equivale a inhibición enzimática directa (TKI)**; para inhibidores enzimáticos debe usarse Modo A (fenocopia del *knockdown*) o Modo B (reversión de la firma de señalización downstream).

### 5.3 Confianza Calibrada por Consulta y Abstención Explícita (`Abstain / Low Signal`)

Inspirado en la calibración de incertidumbre de `AlphaFold Kinome` y en los fallos de `v0.1` (`GPNMB:up` devolviendo `tau = +100` sobre ruido), toda consulta en `v0.2` emite un bloque `QueryConfidence`:

| `ConfidenceStatus` | Condiciones disparadoras (auditables en `reasons`) | Comportamiento de salida |
| :---: | :--- | :--- |
| **`abstain`** | (a) Cobertura génica medida `< min_measured_genes` (p. ej. `< 10` en Modo B o `0` dianas medidas en Modo C); (b) Modo C con `n_eligible == 0` / `low_dynamic_range_alert` (efecto máximo del catálogo `< delta_min`); (c) diana con `basal_status == "measured"` y `basal_mean_expr == 0.0` al pedir represión `down`; o (d) ningún candidato supera el suelo de ruido nulo (`max |tau| < tau_floor` y `min fdr_bh > fdr_floor`). | Devuelve `results = []` (o candidatos marcados explícitamente como *exploratorios bajo piso de ruido* solo si el usuario pasa `allow_low_signal=True`), **nunca `tau = ±100` sobre vacío**, junto a recomendación accionable (p. ej. otro pack o modo). |
| **`low`** | Cobertura parcial baja (`< 30%` de la firma), pocas líneas medidas (`n_lines_measured < 3` en pack multi-línea), o consulta en dominio terapéutico débil conocido (Gate A: `neuro_cardiovascular` / GPCR en monocultivo tumoral). | Devuelve ranking con advertencia prominente de baja confianza y causas estructuradas. |
| **`moderate`** | Cobertura y señal estadísticamente por encima del fondo nulo pero con consenso multi-línea moderado o `fdr_bh` limítrofe. | Devuelve ranking con notas de contexto. |
| **`high`** | Alta cobertura génica medida, señal significativa (`fdr_bh < 0.05` / `|tau| >= 90`) y consenso reproducible entre múltiples líneas celulares. | Devuelve ranking prioritario con trazabilidad completa. |

---

## 6. Plugin Capa 3 — Contrato Empíricamente Verificado de `google/cellgemma-e4b`

> **Aislamiento arquitectónico (`ADR-006`):** En `v0.2`, `google/cellgemma-e4b` (`Apache-2.0`) opera como **Plugin #1 opcional de Capa 3 (`EvidenceTier = "virtual_cell_gpu"`)** dentro de `src/phenocel/predictors/cellgemma/`. Todo el contrato empírico verificado en `v0.1` (Gates `1–5` y `A–C`) se conserva íntegro y sin degradación.

### 6.1 Arquitectura y Formulación Residual Stage 1 + Stage 2 (`NumPyExpressionDecoder`)

- **Checkpoint:** `google/cellgemma-e4b` (`Gemma4ForCausalLM`, `model_type: "gemma4_text"`, `42` capas, `8B` parámetros totales / `~4.5B` efectivos con PLE, `vocab_size = 282240`, `vocab_size_per_layer_input = 282240`, `tie_word_embeddings = true`, `15.46 GB` en `3` shards `bfloat16`, `~19,881` símbolos HGNC atómicos).
- **Línea base *mean-shift*:** $\mathbf{b} = \max(\mathbf{0},\; \mathbf{c} + \bar{\boldsymbol{\delta}}_{\text{global}})$ usando `decoders/<dataset>/mean_delta_global.json`.
- **Stage 1:** tokens ordenados firmados `+GENE` / `-GENE` (desduplicación `first_occurrence_wins_across_signs` antes de Stage 1 y Stage 2; con signo $s_{g,m} \in \{+1, -1\}$ y rango 1-indexado $r_{g,m} \ge 1$: $w_{g,m} = s_{g,m} / \log_2(r_{g,m} + 1)$).
- **Stage 2 (`ExpressionDecoder`, 13 decodificadores MLP de `12,100 B` en `model.safetensors`, ejecutado en NumPy puro vía `safetensors.numpy`, paridad verificada `< 1.2e-6` vs PyTorch):**
  - Entrada 13-D: $\mathbf{z}_i = [\text{is\_up}_i,\; r_i^{(0)},\; n_+,\; n_-,\; 0,0,0,0,0,0,0,1,\; b_i]^\top$, donde $\text{is\_up}_i \in \{1.0, 0.0\}$ es el indicador binario de polaridad (`+GENE` vs `-GENE`) y $r_i^{(0)} \in \{0, 1, \dots\}$ es el **rango 0-indexado** dentro de su lista.
  - `BatchNorm1d(13)` (aplicado **una sola vez**, verificando `bn0.* == mlp.0.*`, $\epsilon = 10^{-5}$) → 3 bloques `Linear + ReLU` (`13 -> 32 -> 32 -> 32`) → `Linear(32, 1)` → $x_i$.
  - *Soft-clamp* exponencial no negativo ($\varepsilon = 10^{-6}$, $M = 88.0$):
    $$b_{i,\text{safe}} = b_i - \begin{cases} \varepsilon & \text{si } x_i \ge 0 \\ -\varepsilon & \text{si } x_i < 0 \end{cases}, \qquad \hat{\delta}_i = \begin{cases} x_i + \varepsilon & \text{si } x_i > 0 \\ b_{i,\text{safe}} \left(\exp\left(\min\left(\frac{x_i}{b_{i,\text{safe}}}, M\right)\right) - 1\right) + \varepsilon & \text{si } x_i \le 0 \end{cases}$$
    Reconstrucción: $\hat{\mathbf{y}} = \max(\mathbf{0}, \mathbf{b} + \hat{\boldsymbol{\delta}})$ (clamp defensivo contra `-1.455e-11` en `float32`), $\widehat{\text{LFC}} = \hat{\mathbf{y}} - \mathbf{c}$.

### 6.2 Plantilla Estricta de Prompt (No Conversacional)

- **Envoltorio Gemma 4 exacto (`add_special_tokens = False`, cero `system prompt`, cero `<|think|>`):**
  ```text
  <bos><|turn>user
  {prompt}<turn|>
  <|turn>model
  ```
- **Parámetros cerrados (Gates 1 y 3):** `do_sample = True`, `temperature = 0.7`, `max_new_tokens = 4096` (`Top-50 RBO_0.9 = 0.9945`, elimina `56.7%` de bucles de cola), `n_repeats = 5`, `eos_token_id = [eos_token_id, convert_tokens_to_ids("<turn|>")]`.
- **Preámbulo *verbatim*:**
  `Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.`
- **Cuerpo fijo:** `{PREAMBLE}\n\n{perturbation_text}\n\nSource: {top_1000_ctrl_genes}\n\nMean Global prediction: {top_1000_baseline_genes}\nTarget: `
  - Molécula pequeña: `Drug name: ...\nDrug SMILES: ...\nConcentration: X uM`.
  - CRISPRi: `Gene knockdown: {kg_sentences[GENE]}` (nunca símbolo desnudo; filtrar entradas inválidas como `OPRK1`/`VDR`/`VEGFA`).
  - Combinatoria: concatenación secuencial de bloques individuales.

### 6.3 Renormalización UMI, Cuantización Segura (Gate 5) y Límites Verificados (Gates A–C + `V2-Gate-B3`)

- **Renormalización UMI `k562 -> tahoe`:** `12142.0 -> 1543.0` UMIs vía `expm1 -> scale -> log1p` sobre `18,127` genes compartidos (`99.87%` masa UMI, `100/100` invariancia ordinal `Source:`). Nunca transferir `decoders/tahoe` a fármacos en `RPE1` (Stage-1-only experimental).
- **Cuantización local (Gate 5):** mantener obligatoriamente `"lm_head"`, `"embed_tokens"`, `"embed_tokens_per_layer"` y las `85` proyecciones PLE en `bfloat16` (`BNB_SKIP_MODULES`). Política: `nf4` (`9.02 GB`) default local small-molecule con `precision_warning`; `int8` (`10.78 GB`) alta fidelidad CRISPRi; `bf16` (`14.40 GB`) referencia.
- **Límites verificados en Gates A–C:**
  - *Dosis-respuesta (`Gate C PASS`):* sensibilidad real `1.912×` (`p = 1.82e-12`), concordancia Tahoe real `5/0.05` oncología Spearman `0.6406` / Pearson `0.7482`, `3×3` `PDS = 0.928`, pero meseta de `acute_stress_z` a `5.0 uM` por saturación a `4,096` tokens.
  - *Contexto no tumoral y combinatorias (`Gate B PARTIAL`):* `RPE1` CRISPRi `in_distribution` `PASS` (`PDS = 0.7494`, especificidad `2×2` `p = 2.33e-8`); `B2a` dual-CRISPRi `linear_composition_only` (`active rho = 0.1393 < 0.15`); `B2b` dual-drug `reproducible_nonadditive_model_residual` (`active rho = 0.4422`, `PDS = 1.000`, `wet_lab_combinatorial_ground_truth_benchmarked = False`).
  - **Ablación pendiente prioritaria (`V2-Gate-B3` en `V2-S0`, `<= $0.50` GPU):** reemplazar `Drug name: <nombre>` por `Drug name: COMPOUND_001` manteniendo SMILES canónico idéntico en `50` fármacos (`2` ramas pareadas × `n_repeats=3`, simetría `i != j`) para cuantificar la fidelidad real sobre moléculas propietarias anónimas.

---

## 7. Protocolo de Validación 2026 y *Biological Sanity Gates* en CI

### 7.1 Prohibición Metodológica Permanente

De acuerdo con Ahlmann-Eltze *et al.* (*Nature Methods*, 2025) y el protocolo *Virtual Cell Challenge*, **queda estrictamente prohibido reportar el Pearson global sobre expresión absoluta $\operatorname{Pearson}(\hat{\mathbf{y}}, \mathbf{y})$ como métrica principal**. Toda evaluación cuantitativa de perturbaciones o cuantización debe reportar **PDS** (intra-estrato sobre residuo descontaminado), **DES / $\Delta$-Pearson y $\Delta$-Spearman sobre LFC**, y **Top-50 Jaccard / $\text{RBO}_{0.9}$** (más AUROC/Recall@K/MRR/Hit@K en cribado inverso con equidad de permutación completa en dos escalones sin recortar el denominador).

### 7.2 Suite de Benchmarks `v0.2` (`benchmarks/results_v0.2.json`)

> **Principio rector de presentación (anti-hype y honestidad científica):** la suite `v0.2` evalúa el motor sobre **ablaciones justas en los mismos datos** (probando la ganancia del algoritmo frente a *baselines* ingenuos), **comparativas externas simétricas** (declarando con igual visibilidad dónde lidera el *baseline* externo) y **fiabilidad/seguridad operativa** (abstención, Tara y separación estricta `commercial_safe` vs `academic_nc`). La referencia a `v0.1.0` (`CellGemma` precomputado) se presenta únicamente como **nota breve de migración** (*por qué pivotamos a Experimental-First*), nunca como rival principal.

1. **Benchmark 1 — Ablación Algorítmica, *MoA Self-Retrieval* y *Scaffold-Hopping* (`ECFP4 Tanimoto >= 0.40` o mismo *Bemis-Murcko* enmascarado):** sobre `tahoe_100m_full` genoma completo (`commercial_safe`, anotaciones `Open Targets` + `Tahoe`) estratificado por dosis, consenso multi-línea y dominio terapéutico, contrastando explícitamente el motor `v0.2` (`col_then_row_zscore` + consenso `Tukey's Trimean` + espacio funcional offline `pathway_ulm` + colapso *scaffold*) frente a *baselines* simples sobre los **mismos datos** (coseno/`LFC` crudo, `XSum` binario y `cell_eval` 2k-HVG) y frente al *baseline* químico 2D **`ECFP4`** (con nota breve de migración respecto a `v0.1.0`).
2. **Benchmark 2 — Modo A (`Replogle K562 / RPE1` CRISPRi ↔ `tahoe_100m_full`):** recuperación de inhibidores canónicos con ablación de normalización/consenso/vías sobre los mismos datos y evaluación simétrica frente a **`SigCom LINCS`** en universo compartido biyectivo 1:1 (`InChIKey-27`), destacando también controles biológicos limpios (`MTOR` → `Rapamycin`/`AZD-8055`) y la mitigación de amplitud vía `phenocel pack import lincs`.
3. **Benchmark 3 — Modo B Reversión de Enfermedad (Moderno RNA-seq/scRNA-seq + Histórico Comparable):**
   - *Moderno RNA-seq/scRNA-seq (primario):* firmas públicas de validación de **`DrugReflector` (`Zenodo 10.5281/zenodo.16921906`, `CC-BY-4.0`, polaridad verificada en `V2-S0`)** comparando `WXSum`/`WXCos`, consenso multi-línea `Tukey's Trimean`, espacio funcional offline (`Hallmark+PROGENy` + regulones TF cero-taint `CC-BY-4.0`) y *baselines* ingenuos sobre los mismos datos.
   - *Histórico comparable:* las 7 cohortes humanas `CREEDS/GEO` + `Open Targets 26.09` (`benchmarks/s3c_mode_b_cohorts_v0.1.json`) para divulgar simétricamente frente a **`SigCom LINCS`** (`0.6446` en `K=225`) y `cell_eval` 2k-HVG (`21.85%` vs `93.95%` cobertura), con nota breve de migración respecto a `v0.1.0` (`0.5053`).
4. **Benchmark 4 — Fiabilidad Científica, Viabilidad (`commercial_safe` vs `academic_nc`), Modo C y Operación Agéntica:**
   - **Viabilidad separada en dos columnas (decisión legal `V2-S3`):** (a) **perfil `commercial_safe` por defecto** (`EmeraldBay` 5d `CC-BY-4.0`: `91/91` en `emeraldbay`, `33/1,137` [`11/379`] en `tahoe_100m_full` + `1,104` estrictamente `not_measured` + Szalai desglosado `acute_stress_z`/`prolif_arrest_z` bajo política `oncology` vs `non_oncology`); y (b) **perfil `academic_nc` opt-in** (`--include-prism-24q2 --allow-non-commercial`, `270/379`, `ROC-AUC = 1.000` de `V2-Gate-F`), sin mezclar nunca ambos perfiles.
   - **Calibración de abstención, Tara y Modo C:** tasa de `Abstain / Low Signal` en controles negativos de ruido nulo real (`95–100%`), Modo C moderado (`GPNMB:up`, `EGFR:down` en K562 + aviso `mRNA != TKI`), y prueba cuantitativa de la **Regla de Tara** (`not_measured` enmascarado vs imputación a `0.0`).
   - **Métricas operacionales y agénticas:** latencia CPU real (`<1 s` en `25,321` genes × `50` líneas), `0` sockets HTTP salientes (*air-gapped* por defecto), tamaño de payload MCP (`<= 4 KB` en `simulate_perturbation`, `ProvenanceBlockV2` solo raíz) y `0` escapes en *sandbox* de `export_report`.
5. **Benchmark 5 — Ficha de Capacidades y Límites de Capa 3 (`google/cellgemma-e4b`):** consolidado reproducible (`$0` GPU adicional) de Gates `1–5`, `A–C` y **`V2-Gate-B3` (`COMPOUND_001`)** como auditoría honesta del plugin opcional `virtual_cell_gpu`, nunca como competición contra la Capa 1.

### 7.3 *Biological Sanity Gates* Obligatorios en CI (`tests/sanity/`)

Todo PR y release en GitHub Actions debe superar una batería determinista rápida de cordura biológica (sobre fixtures reales compactos, CPU puro) que **bloquea el build** si falla cualquiera de estos invariantes:
- **Regla de Tara:** inyectar `NaN` (`not_measured`) vs `0.0` cambia `n_genes_measured`, `n_lines_measured` y `basal_status` con cero imputación silenciosa a `0.0`.
- **Abstención en Modo C:** una diana sin rango dinámico (tipo `GPNMB:up` inerte) o con `basal_mean_expr == 0.0` al pedir `down` (tipo `EGFR:down` en K562) **DEBE** emitir `ConfidenceStatus == "abstain"` y **nunca** devolver `tau >= 90`.
- **Controles positivos biológicos:** ejes canónicos expresados en el pack (`MTOR` ↔ rapálogos con colapso de *scaffold*, `HDAC1` ↔ inhibidores HDAC, `ABL1` ↔ TKIs en contextos con cobertura) recuperados en el percentil esperado; cero aparición de filtros solares/inertes en Top-5.
- **Pureza `commercial_safe` y privacidad *air-gapped*:** cero packs `academic_nc` cargados por defecto y cero sockets HTTP salientes en `search`/`reverse`/`target`/`explain` con configuración por defecto.

---

## 8. Referencias Científicas Clave

1. **Svensson, V. *et al.* / Tahoe Bio (2026).** *Rhaister & Tahoe-100M / EmeraldBay Differential Expression Atlases.* bioRxiv / Hugging Face (`CC0-1.0`, `CC-BY-4.0`, `Apache-2.0`).
2. **Arc Institute (2026).** *`cell-eval2` & Virtual Cell Challenge 2026 Results.* (`MIT`).
3. **Google DeepMind (2026).** *CellGemma (`google/cellgemma-e4b`, Apache 2.0)* y *AlphaFold Kinome* (dic 2026, `CC BY-NC 4.0`, referencia de calibración y receta externa Ser/Thr).
4. **Replogle, J. M. *et al.* (2022).** *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq.* **Cell**, 185(14), 2559–2575 (`CC-BY-4.0`).
5. **Subramanian, A. *et al.* (2017).** *A Next Generation Connectivity Map: L1000 Platform.* **Cell**, 171(6), 1437–1452.
6. **Cheng, J. *et al.* (2014)** (*BMC Bioinformatics*) · **Yang, C. *et al.* (2022)** (*eLife*) · **Zhang, Z. *et al.* (2024)** (*Bioinformatics*).
7. **Szalai, B. *et al.* (2019).** *Signatures of cell death and proliferation in perturbation transcriptomics data.* **NAR**, 47(19), 10010–10026.
8. **Badia-i-Mompel, P. *et al.* (2022).** *decoupleR: ensemble of computational methods to infer biological activities from omics data.* **Bioinformatics Advances** *(formulación de `ULM` y `WMean`)*.
9. **Ahlmann-Eltze, C., Huber, W. & Anders, S. (2025).** *Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines.* **Nature Methods**.
10. **Cellarity (2025).** *DrugReflector* (**Science**, oct 2025; firmas públicas de benchmark en Zenodo `10.5281/zenodo.16921905`).
11. **Wang, Z. *et al.* (2016).** *CREEDS.* **Nature Communications**, 7, 12846 (`CC-BY-4.0`) · **Ochoa, D. *et al.* (2023).** *Open Targets Platform.* **NAR** · **DepMap/PRISM Consortium** (`CC-BY-4.0`).
12. **Evangelista, J. E. *et al.* (2022).** *SigCom LINCS.* **NAR** · **Webber, W. *et al.* (2010).** *Rank-Biased Overlap (RBO).* **ACM TOIS**.
