---
name: modal-batch-ops
description: Safe, cost-controlled runbook for running PhenoCel Layer 3 GPU workloads on Modal (V2-Gate-B3 COMPOUND_001 ablation, optional live endpoints, legacy batch reference) with Volume weight caching, checkpointing, budget guards, failure isolation, and zero idle apps.
---

# Runbook: Operaciones Seguras de GPU en Modal (Capa 3 `v0.2`)

> **Ámbito en `v0.2`:** El ETL de atlas experimentales de `v0.2` corre en **CPU local (`$0` GPU)**. Activa esta skill únicamente para workloads GPU de Capa 3 en Modal: **`V2-Gate-B3` (`Drug name -> COMPOUND_001`, `~$0.30–$0.35`, `--max-budget-usd 0.50` en `V2-S0`)**, mantenimiento de `scripts/serve_modal_endpoint.py` (`V2-S5`), o benchmarks GPU futuros en `v0.3+`.

## 1. Reglas de Control de Coste (Antes de Lanzar Cualquier Job)

1. **Modal Volume obligatorio para pesos:** Nunca descargues los `15.46 GB` de `google/cellgemma-e4b` dentro del arranque de cada worker. Reutiliza el `modal.Volume` persistente `phenocel-hf-cache` montado en `/cache/hf` con `HF_HOME=/cache/hf`.
2. **Escala progresiva y guarda dura de presupuesto (`--max-budget-usd`):**
   - Ejecuta siempre `--stage plan` (CPU `$0`) y un micro `--stage smoke` antes de lanzar la corrida completa.
   - Fija siempre `--max-budget-usd` (p. ej. `$0.50` para `V2-Gate-B3`), `timeout` explícito en `@app.function`, `modal.Retries(max_retries=0)` y `scaledown_window=60` en endpoints HTTP para coste `0 €` en reposo.
3. **Stage 2 y análisis estadístico siempre en CPU:** Nunca gastes segundos de GPU ejecutando `NumPyExpressionDecoder` (12.1 KB) ni cálculos `PDS`/`DES`/`RBO`/matrices nulas. La GPU genera exclusivamente los strings crudos de Stage 1 (`+GENE`/`-GENE`).
4. **Higiene obligatoria post-run:** verifica siempre **`modal app list = 0`** apps activas al terminar.

## 2. Resiliencia e Idempotencia

1. **Clave idempotente:** Indexa cada tarea por `prompt_sha256` (o `(experiment_id, perturbation_id, repeat_idx)`).
2. **Checkpointing incremental:** Persiste shards JSONL en `phenocel-index-staging` con `volume.commit()` periódico y soporte `resume=True` al relanzar.
3. **Aislamiento de fallos y *circuit breaker*:** Captura excepciones por tarea sin abortar el lote; detén el job si `error_rate > 1%` o `head500_malformed_token_rate > 1%` (`malformed_token_rate > 8%` en cola completa).

## 3. Validación Post-Run y Cierre de Gates

1. Descarga artefactos crudos y ejecuta `--stage analyze --offline` dos veces comprobando **determinismo bit-a-bit** (excluyendo timestamps/latencias), `0 NaN/Inf` en JSON y `0` rutas locales de usuario.
2. Registra en `docs/SESSION_LOG.md`: GPU usada, duración exacta, coste bruto en USD, throughput (`tok/s`), `modal app list = 0` y valores medidos exactos del Gate (`V2-Gate-B3`).

---

## 4. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar aquí imágenes de contenedor probadas, compatibilidad real de `vLLM`/`transformers 5.x` con PLE de Gemma 4, *throughput* real por GPU, costes medidos y trampas reales de Modal.

- **S1B (Serving `Gemma4ForCausalLM` en `NVIDIA L40S`):** `vllm==0.34.0` (`transformers==5.22.2`, `torch==2.14.0+cu130`) supera el filtro de fidelidad (`99.995%` sintaxis / `99.990%` vocabulario) y logra `268 tok/s` en Gate 1 (5.7× vs `transformers==5.25.0` a `47.2 tok/s`) y **`837 tok/s` (`8.80 perts/min`)** en batch continuo de 32 (`240/240` tareas, 0 errores, ~$2.18 acumulado S1B); `sglang==1.0.0` (`transformers==5.19.0`) falla en inicialización por `AmbiguousGlobalPerLayerAttributeError: 'head_dim'`.
- **S1B (Trampa Zero-PyTorch en retornos Modal y aislamiento de Apps):** nunca devolver `torch.__version__` (`TorchVersion`) sin `str(...)` ni objetos no-JSON desde funciones remotas hacia un host sin PyTorch (`DeserializationError`); sanear todo payload remoto vía `json.loads(json.dumps(...))`, aislar imágenes incompatibles en sub-Apps Modal separadas y usar checkpointing JSONL por `prompt_sha256` con `volume.commit()` y `resume=True`.
- **S2B (Throughput `vllm==0.34.0`, `modal==1.7.0` y *circuit breaker* de doble nivel):** Con `max_model_len=12288`, `max_num_seqs=128`, `gpu_memory_utilization=0.92`, `enable_prefix_caching=1` y `chunk_tasks=250`, `NVIDIA L40S` alcanza **`1,679 tok/s`** globales (`1,800 tok/s` en `k562_aligned`, `29,770` tareas por `~$22.62` brutos). En ~`1.6%` de secuencias `tahoe_renorm` a `4,096` tokens aparecen bucles espaciados tardíos (`+ rats`, `- Fug`) tras `850–1,980` genes válidos: usar *circuit breaker* doble (`error_rate <= 1%`, `head500_malformed_token_rate <= 1%` y `malformed_token_rate <= 8%`). En `modal==1.7.0`, no usar `from __future__ import annotations` ni `float` en `modal.parameter(...)`.
- **S3B (Gate 5 `bitsandbytes` `MatMul8bitLt` OOM en C++, tope presupuestario y consistencia cross-engine en `NVIDIA L40S`):** A `pad_len=4914` en `L40S`, `bitsandbytes==0.50.2` `int8` (`Linear8bitLt`, `2.88×` más lento que `bf16` vs `nf4` `1.15×` más rápido) aborta en C++ (`ops.cu:421`, `exit(1)`) ante OOM en `bs=50` sin lanzar `torch.cuda.OutOfMemoryError` capturable en Python: iniciar sondas de batch en `bs=25`, fijar `device_map={"": 0}`, `modal.Retries(max_retries=0)`, `logging.getLogger("bitsandbytes").setLevel(logging.ERROR)` y guarda dura `--max-budget-usd`. La paridad cross-engine medida entre `transformers==5.25.0` (`bf16`) y `vllm==0.34.0` (`PDS_cos=0.9844`, `tau_rho=0.9443`) habilita ambas imágenes.
- **S4A (Endpoints HTTP `@modal.asgi_app()` con `vllm.LLM` síncrono y secretos *opt-in*):** En endpoints ASGI de Modal respaldados por `vllm.LLM` offline (síncrono y no *thread-safe*), serializar `asyncio.to_thread(self._generate_stage1_vllm, ...)` con `asyncio.Lock` para impedir corrupción concurrente, y vincular el secreto Bearer *fail-closed* mediante `modal.Secret.from_name(...)` controlado por variable de entorno (`PHENOCEL_MODAL_SECRET_NAME`).
- **V2-G2 (`699/699` tareas en `1× L40S` por `$0.8098` brutos):** `vllm==0.34.0` con `max_model_len=12288`, `max_num_seqs=128`, `enable_prefix_caching=1` alcanzó `1,477.97 tok/s` (`head500_malformed=3.06e-5`, `0` errores, `7` commits en `v2_g2/`, `modal app list = 0`) — excelente plantilla base para el micro-gate `V2-Gate-B3` (`300` tareas pareadas, `~$0.30–$0.35`, `--max-budget-usd 0.50`).
