---
name: cellgemma-contract-check
description: Step-by-step verification runbook for google/cellgemma-e4b non-conversational prompt formatting, pure-NumPy Stage 2 ExpressionDecoder parity (<1e-5), K562-to-Tahoe UMI renormalization (12142->1543), and 2026 quantization metrics (PDS/DES/Top-50 RBO).
---

# Runbook: Verificación del Contrato `google/cellgemma-e4b`

Activa esta skill siempre que implementes, modifiques o revises `prompt_builder.py`, `decoder_numpy.py`, `index/alignment.py`, `backends/`, o `benchmark_quantization.py`.

## 1. Checklist del Prompt (Stage 1)
Verifica contra `docs/SCIENTIFIC_METHODOLOGY.md` (Sección 1.2):
- [ ] **Envoltorio exacto de turno Gemma 4:** `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`.
- [ ] **Tokenización:** `add_special_tokens=False` obligatorio (sin doble `<bos>`).
- [ ] **Cero modo chat/thinking:** Sin `system prompt`, sin `<|think|>`, sin preguntas en lenguaje libre.
- [ ] **Preámbulo verbatim:** Exacto carácter por carácter (`"Examine how the single-cell sample, captured in 'Source:'..."`).
- [ ] **Secciones en orden fijo:** Preamble → Perturbation → `Source:` (top-1.000 genes `> 0`, mayúsculas HGNC) → `Mean Global prediction:` (top-1.000 de `max(0, ctrl + mean_delta_global)`) → `Target: `.
- [ ] **Modalidades:**
  - Molécula pequeña: `Drug name: ...\nDrug SMILES: ...\nConcentration: X uM` (SMILES canónico RDKit).
  - CRISPR knockdown: `Gene knockdown: {kg_sentences[GENE]}` (nunca el símbolo génico solo).
  - Citoquinas: símbolo génico + entrada en `kg_sentences.json`.
  - Combinatorias: bloques individuales concatenados en secuencia.
- [ ] **Parámetros de muestreo:** `do_sample=True`, `temperature=0.7`, `eos_token_id=[eos_token_id, eot_id]` donde `eot_id = convert_tokens_to_ids("<turn|>")`.

## 2. Checklist de Paridad Stage 2 (`NumPyExpressionDecoder`)
Verifica contra la referencia oficial de PyTorch en `docs/SCIENTIFIC_METHODOLOGY.md` (Sección 1.1):
- [ ] Pesos cargados únicamente con `safetensors.numpy` (`decoders/<dataset>/model.safetensors`, `12.1 KB`) sin importar `torch` en el módulo de producción.
- [ ] Vector de entrada de 13 dimensiones: `[is_up, float(rank), float(len(up)), float(len(down)), 0, 0, 0, 0, 0, 0, 0, 1, baseline[idx]]`.
- [ ] `BatchNorm1d(13)` en modo evaluación (`running_mean`, `running_var`, `weight`, `bias`, `eps=1e-5`) + 3×(`Linear` + `ReLU`) + `Linear(32, 1)`.
- [ ] Activación *soft-clamp* exponencial (`eps=1e-6`, `max_exp_arg=88.0`) verificando `predicted_expr = baseline + residual_vec >= 0` incluso para activaciones fuertemente negativas (`x = -1000.0`).
- [ ] Test `tests/unit/test_decoder_parity.py`: `np.allclose(numpy_out, torch_out, atol=1e-5, rtol=1e-5)` en verde sobre `tahoe` y `k562` (incluyendo casos borde: lista vacía, solo `+GENE`, solo `-GENE`, gen con `baseline == 0.0`).

## 3. Checklist de Alineamiento de Linaje (`k562_aligned`)
Verifica contra `docs/SCIENTIFIC_METHODOLOGY.md` (Secciones 1.3 y 2.1):
- [ ] Suma UMI verificada: `tahoe` = `1543.0`, `k562` = `12142.0`, intersección exacta = `18,127` genes.
- [ ] Renormalización `k562 -> tahoe`: `u = expm1(c_k562)` → escalar a suma exacta `1543.0` sobre los `18,127` genes compartidos → `log1p`, rellenando con `0.0` los genes exclusivos de `tahoe`.
- [ ] **Test de invariancia ordinal:** comprobar que los top-1.000 genes de `Source:` de una célula K562 renormalizada tienen el **mismo orden exacto** que los de la célula K562 original (intersectada a los 18.127 genes).
- [ ] Confirmar que no existen `NaN`, `Inf` ni valores negativos tras la renormalización.

## 4. Checklist de Cuantización y Métricas 2026 (Gate 5)
- [ ] En `8-bit` y `4-bit NF4`, pasar `llm_int8_skip_modules` incluyendo explícitamente **`"lm_head"`**, `embed_tokens`, `embed_tokens_per_layer` y las 3 familias **PLE** (`85` proyecciones lineales) en **`bfloat16`**, fijar `device_map={"": 0}` y emitir `precision_warning` diferenciando moléculas pequeñas (`nf4` viable) de cabeza ordinal CRISPRi (`int8` / `bf16` recomendado).
- [ ] Reportar obligatoriamente: **PDS primario intra-estrato sobre `residual_delta = predicted_expr - baseline`** (descontaminado de `mean_delta_global`), **DES**, **$\Delta$-Pearson y $\Delta$-Spearman sobre `LFC`**, y **Top-50 Jaccard firmado + $\text{RBO}_{0.9}$** comparados contra el techo estocástico **`bf16` vs `bf16`**.
- [ ] **BLOQUEAR** cualquier tabla o script que reporte Pearson global sobre expresión absoluta (`Pearson(y_hat, y)`) como métrica principal.

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Añadir aquí hallazgos empíricos reales sobre `google/cellgemma-e4b`, `transformers 5.x`, decodificadores Stage 2, alineamiento de linaje o cuantización a medida que se verifiquen en S1A–S5.

- **S0 (Verificado en HF):** `controls_sample.json` solo incluye `tahoe` (`1543.0` UMIs exactos, `19,720` genes, `EGFR=0.895`, `GPNMB=0.001`) y `k562` (`12142.0` UMIs exactos, `18,238` genes, `EGFR=0.000`, `HBG2=2.503`), con `18,127` genes en común y 13 decodificadores Stage 2 de `12.1 KB` (`[32, 32, 32]`).
- **S1A (Verificado en HF rev `6212145e...`):** `decoders/{tahoe,k562}/model.safetensors` (`12,100` bytes exactos) almacena las claves `bn0.*` duplicadas en `mlp.0.*` (mismo `BatchNorm1d(13)`, `running_var` hasta `5.6e-45`, `bn_eps=1e-5`; aplicar BN **una sola vez**) y las capas lineales en `mlp.{1,3,5,7}`. El `forward` oficial combina `x >= 0` en `ctrl_safe` con `x > 0` en `where` (produciendo `NaN` únicamente en el punto `(x == 0.0, ctrl == 1e-6)`): envolver la división en `np.errstate` para cero warnings y paridad 1:1 (`< 1.2e-6` verificada en `tahoe`/`k562`).
- **S1A (`kg_sentences.json`):** las `19,881` entradas verificadas ya prefijan cada descripción con `{GENE}\n`; en modalidad `cytokine` evitar duplicar `{GENE}\n{GENE}`.
- **S1B (Muestreo y pre-tokenización multi-motor):** `generation_config.json` fija `top_k=64, top_p=0.95` (heredados implícitamente por `transformers.generate`); pre-tokenizar una sola vez con `add_special_tokens=False` validando `<bos>` único y pasando `prompt_token_ids`/`input_ids` directamente a `transformers` (con `padding_side="left"`), `vLLM` y `SGLang`.
- **S1B (Bucles de cola, Stage 2 real y escala `sciplex`):** a `temperature=0.7`, `56.7%` de generaciones sin tope entran en bucles repetitivos hasta `8192` (~`2.0` tokens BPE por `+GENE`/`-GENE`); fijar `max_new_tokens=4096` (`Top-50 RBO=0.9945`, `Top-150 Jaccard=0.9911`) y desduplicar `(up, down)` por primer rango antes de Stage 1 y Stage 2. En `k562/model.safetensors`, los signos son coherentes en distribución (`92.4%` `+GENE>0` / `85.7%` `-GENE<0` en `rank<50`), pero `baseline + delta` puede dar `-1.455e-11` (`float32` 1 ULP) → aplicar `np.maximum(0.0, predicted_expr)` al poblar `PerturbationPrediction`. `decoders/sciplex/` (`18,947` genes, `bn0.running_mean[12]=0.1482` ≈ `1000.0` UMIs) pierde el desempate frente a `tahoe_renorm @ 0.5 uM` (`1543.0` UMIs, `18,127` genes, `99.87%` masa UMI).
- **S2A (`kg_sentences.json` y verificación real de alineamiento `k562 -> tahoe`):** `kg_sentences.json` (`19,881` entradas) contiene al menos 3 genes con entrada inválida o símbolo desnudo (`OPRK1`, `VDR`, `VEGFA`) que deben filtrarse con la misma regla de `prompt_builder._lookup_kg_sentence`. Sobre las `100/100` células reales de `k562` en `controls_sample.json`, la renormalización `12142.0 -> 1543.0` UMIs (`src/phenocel/index/alignment.py`) retiene una media del `99.869%` de la masa UMI (`18,127` genes compartidos) y preserva al `100%` el orden exacto de los top-1.000 genes de `Source:`.
- **S3B (Gate 5 `BNB_SKIP_MODULES`, `PDS` descontaminado y firmas cortas `XCos`):** En `transformers==5.25.0` + `bitsandbytes==0.50.2`, pasar `llm_int8_skip_modules` desactiva la exclusión por defecto de `lm_head`: incluir **siempre** `"lm_head"` junto a `embed_tokens`, `embed_tokens_per_layer` y las 3 familias PLE (`85` lineales = `157.5 MiB` en `bf16`; `nf4` [`9.02 GB`, `1.15×` más rápido que `bf16`] retiene `99.4%` PDS y `93.7%` RBO global pero dispersa la cabeza ordinal en CRISPRi K562 [`71.2%` vs `81.6%` en `int8`]). Evaluar `PDS` primariamente **intra-estrato** sobre `residual_delta = predicted_expr - baseline` con semillas independientes por configuración (modelo colapsado = `0.5000` exacto vs `0.6731` sesgado en `predicted_lfc` agrupado por `mean_delta_global`). En `DualSpaceScorer`, firmas cortas (`L < top_n`) atenúan $|\tau|$ en `*_xsum` pero inflan la cola $|\tau| \ge 95$ ~3–4× en `*_xcos`.
- **S3C (Dominio biológico de `google/cellgemma-e4b`, análogo `TAS` limpio y dosis `0.5 uM` vs L1000 `10 uM`):** En `core_clinical` (`non_toxic_z_le_2`), la señal predictiva de Stage 1 `XSum+tau` se concentra donde existe diana intracelular expresada (`mean_expr >= 0.10`: `mAUC=0.5910` Tahoe / `0.5851` K562 vs `0.5273` en dianas no expresadas; MoAs intracelulares/oncológicos `mAUC=0.6353` Tahoe [`+0.0558` sobre coseno ingenuo] vs `0.5323` en GPCR/canales neuro-cardiovasculares, mientras en anti-infecciosos [`0.6423` vs `0.6413` naive] solo refleja similitud química previa de SMILES). Como análogo `TAS` de fuerza transcripcional, usar `stage2_l2_norm` (`r(viability) = +0.0594`) y nunca `stage1_mean_directional_stability`, que sufre dilución por tamaño de soporte (`r(stage1_nnz) = -0.4607`). En Modo B sobre 7 cohortes humanas `CREEDS/GEO`, simular a `0.5 uM` reduce las alertas Szalai `Z > 2.0` en Top-25 de `20.6%–21.1%` (`SigCom LINCS`, `10 uM`) a `8.0%` sin filtro y `4.0%` / `0.0%` con guardrails sin perder `Hit@50` clínico (`71.4%` aprobados, `100.0%` aprobados + Fase 3).
- **S4A (Paridad 1:1 en simulación *forward* multi-réplica, Szalai en `w_bar` y allowlist `(context_id, decoder_name)`):** En `ForwardSimulator` (`src/phenocel/inference/simulator.py`), restringir `(context_id, decoder_name)` al allowlist verificado `{("tahoe_solid", "tahoe"), ("k562_aligned", "tahoe"), ("k562_aligned", "k562")}` para impedir desajustes silenciosos de escala UMI (`12,142.0` vs `1,543.0`), calcular `ToxicityAlert` Szalai estrictamente sobre el coseno de `stage1_weights` (`w_bar`, nunca sobre `predicted_lfc`), y al encadenar `simulate_perturbation(..., search_index=True)` poblar `QuerySignature` directamente desde `w_bar` (`float32 -> float64`) + `robust_zscore(float16 -> float64)` en lugar de `signature_query(stage1_up, stage1_down)`.
- **V2-G2 (Simetría `i != j`, combinaciones OLS anti-hype y sensibilidad real a dosis):** Cuando cada repetición usa una célula control distinta (`cell_idx = 0, 1, 2`), toda prueba contra el piso de ruido estocástico (dosis, formato, contexto u orden `A+B`/`B+A`) debe emparejar `i != j` en ambos lados (reportando `same_cell` solo como diagnóstico). En combinaciones, calcular residuos ortogonales OLS sobre `residual_delta` (nunca sobre `predicted_lfc`, que inyecta `-mean_baseline_lfc`) y distinguir consistencia no aditiva interna del modelo (`reproducible_nonadditive_model_residual`, `wet_lab_combinatorial_ground_truth_benchmarked: false`) de epistasis/sinergia *wet-lab*; no transferir `decoders/tahoe` a fármacos en `RPE1` (Stage-1-only experimental). En dosis-respuesta Tahoe (`0.05/0.5/5 uM`), `CellGemma` es sensible a dosis e invariante a `"5 uM"` vs `"5.0 uM"`, pero en citotóxicos potentes `acute_stress_z` hace meseta en `0.5 -> 5.0 uM` por saturación de longitud a `max_new_tokens=4096`.

