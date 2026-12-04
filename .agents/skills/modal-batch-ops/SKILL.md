---
name: modal-batch-ops
description: Safe, cost-controlled runbook for running google/cellgemma-e4b GPU workloads on Modal (S1B smoke test, S2B batch indexing, S3B quantization benchmark) with Volume weight caching, 100-item checkpointing, failure isolation, and Gate 1-5 logging.
---

# Runbook: Operaciones Seguras de GPU en Modal

Activa esta skill antes de escribir o lanzar cualquier script de Modal (`smoke_test_modal.py`, `build_index_modal.py`, `benchmark_quantization.py`, `serve_modal_endpoint.py`) en las sesiones `S1B`, `S2B`, `S3B` y `S4A`.

## 1. Reglas de Control de Coste (Antes de Lanzar Cualquier Job)

1. **Modal Volume obligatorio para pesos:** Nunca descargues los `15.46 GB` de `google/cellgemma-e4b` dentro del arranque de cada worker. Usa un `modal.Volume` persistente (p. ej. `phenocel-hf-cache`) montado en `/cache/hf` con `HF_HOME=/cache/hf`.
2. **Escala progresiva (nunca a ciegas):**
   - Primero valida la imagen de contenedor y la compatibilidad de `Gemma4ForCausalLM` (`transformers 5.x`, PLE) con **1–5 prompts** (`S1B`, coste `< $1`).
   - Solo lanza el batch masivo de `S2B` cuando **Gates 1, 2, 3 y 4** estén cerrados en `docs/SESSION_LOG.md`.
3. **Presupuesto GPU:** Usa `L40S` (48 GB) o `A100-40GB/80GB`. Fija siempre `timeout` explícito en el decorador `@app.function` y `scaledown_window` corto en endpoints HTTP para garantizar coste `0 €` en reposo.
4. **Stage 2 y matrices nulas siempre en CPU:** Nunca gastes segundos de GPU ejecutando `NumPyExpressionDecoder` (12.1 KB) ni calculando la matriz `drug × drug` (`null_distributions.npz`). La GPU genera exclusivamente los strings crudos de Stage 1 (`+GENE`/`-GENE`).

## 2. Resiliencia e Idempotencia en Batch (`S2B`)

1. **Clave idempotente:** Indexa cada tarea por `prompt_sha256` (o `(context_id, perturbation_id, repeat_idx)`).
2. **Checkpointing cada 100 perturbaciones:** Persiste shards parciales (`parquet` o `jsonl`) en un `modal.Volume` de resultados (p. ej. `phenocel-index-staging`) con `volume.commit()` cada 100 perturbaciones y soporte `resume=True` al relanzar.
3. **Aislamiento de fallos:** Envuelve cada perturbación en captura de excepciones. Si un SMILES o gen falla o produce salida vacía/inválida, registra el error en `skipped_entries.jsonl` **sin abortar el lote completo**.
4. **Auditoría de tasa de fallo:** Si la tasa de error supera el **1%** o aparecen tokens malformados (>1% fuera de `+GENE`/`-GENE`), detén el batch e investiga antes de gastar más créditos.

## 3. Validación Post-Batch y Cierre de Gates

Antes de dar por bueno cualquier artefacto generado en Modal:
1. Descarga el resumen y comprueba integridad en CPU local:
   - `stage1_ranks.npz` (CSR `float32`), `stage2_lfc.npy` (`float16`), `null_distributions.npz`, `metadata.parquet`, `manifest.json` (con SHA-256).
   - Cero `NaN` / `Inf` en todas las matrices.
   - Carga local en `< 2 s` y huella RAM `<= 150 MB` por contexto.
2. Registra en `docs/SESSION_LOG.md`:
   - GPU usada, duración real, coste aproximado y throughput (perturbaciones/min).
   - Valores exactos medidos que cierran el Gate correspondiente (Gate 1, 2, 3 o 5).

---

## 4. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar aquí imágenes de contenedor probadas, compatibilidad real de `vLLM`/`SGLang`/`transformers 5.x` con PLE de Gemma 4, *throughput* real por GPU, costes medidos y trampas reales de Modal conforme avancen S1B–S4A.

- **S1B (Serving `Gemma4ForCausalLM` en `NVIDIA L40S`):** `vllm==0.34.0` (`transformers==5.22.2`, `torch==2.14.0+cu130`) supera el filtro de fidelidad (`99.995%` sintaxis / `99.990%` vocabulario) y logra `268 tok/s` en Gate 1 (5.7× vs `transformers==5.25.0` a `47.2 tok/s`) y **`837 tok/s` (`8.80 perts/min`)** en batch continuo de 32 (`240/240` tareas, 0 errores, ~$2.18 acumulado S1B); `sglang==1.0.0` (`transformers==5.19.0`) falla en inicialización por `AmbiguousGlobalPerLayerAttributeError: 'head_dim'`.
- **S1B (Trampa Zero-PyTorch en retornos Modal y aislamiento de Apps):** nunca devolver `torch.__version__` (`TorchVersion`) sin `str(...)` ni objetos no-JSON desde funciones remotas hacia un host sin PyTorch (`DeserializationError`); sanear todo payload remoto vía `json.loads(json.dumps(...))`, aislar imágenes incompatibles en sub-Apps Modal separadas y usar checkpointing JSONL por `prompt_sha256` con `volume.commit()` y `resume=True`.
- **S2B (Throughput `vllm==0.34.0`, `modal==1.7.0` y *circuit breaker* de doble nivel):** Con `max_model_len=12288` (prompts S2B de hasta `4,914` tokens + `4,096` gen), `max_num_seqs=128`, `gpu_memory_utilization=0.92`, `enable_prefix_caching=1` y `chunk_tasks=250`, `NVIDIA L40S` alcanza **`1,679 tok/s`** globales (`1,800 tok/s` en `k562_aligned`, `29,770` tareas por `~$22.62` brutos). En ~`1.6%` de secuencias `tahoe_renorm` a `4,096` tokens aparecen bucles espaciados tardíos (`+ rats`, `- Fug`) tras `850–1,980` genes válidos: usar *circuit breaker* doble (`error_rate <= 1%`, `head500_malformed_token_rate <= 1%` en los primeros 500 tokens y `malformed_token_rate <= 8%` en secuencia completa). En `modal==1.7.0`, no usar `from __future__ import annotations` ni `float` en `modal.parameter(...)`.
- **S3B (Gate 5 `bitsandbytes` `MatMul8bitLt` OOM en C++, latencia `int8`, tope presupuestario y consistencia cross-engine en `NVIDIA L40S`):** A `pad_len=4914` en `L40S`, `bitsandbytes==0.50.2` `int8` (`Linear8bitLt`, `2.88×` más lento que `bf16` vs `nf4` `1.15×` más rápido) aborta en C++ (`ops.cu:421`, `exit(1)`) ante OOM en `bs=50` sin lanzar `torch.cuda.OutOfMemoryError` capturable en Python: iniciar sondas de batch en `bs=25`, fijar `device_map={"": 0}`, `modal.Retries(max_retries=0)`, `logging.getLogger("bitsandbytes").setLevel(logging.ERROR)` y guarda dura `--max-budget-usd` antes de despachar tareas (verificando siempre `modal app list = 0` al terminar; gasto real acumulado S1B+S2B+S3B = `$29.49 < $30.00` Modal Starter). La paridad cross-engine medida entre `transformers==5.25.0` (`bf16`) y `vllm==0.34.0` (`PDS_cos=0.9844`, `tau_rho=0.9443`) habilita usar cualquiera de las dos imágenes verificadas en `serve_modal_endpoint.py` (`S4A`) manteniendo compatibilidad con los índices `v0.1`.
- **S4A (Endpoints HTTP `@modal.asgi_app()` con `vllm.LLM` síncrono y secretos *opt-in*):** En endpoints ASGI de Modal respaldados por `vllm.LLM` offline (síncrono y no *thread-safe*), serializar `asyncio.to_thread(self._generate_stage1_vllm, ...)` con `asyncio.Lock` para impedir corrupción concurrente, y vincular el secreto Bearer *fail-closed* mediante `modal.Secret.from_name(...)` controlado por variable de entorno (`PHENOCEL_MODAL_SECRET_NAME`) para no bloquear entornos CPU/test sin secretos remotos.

