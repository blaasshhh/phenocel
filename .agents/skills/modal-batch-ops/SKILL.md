---
name: modal-batch-ops
description: Safe, cost-controlled runbook for running google/cellgemma-e4b GPU workloads on Modal (S1B smoke test, S2B batch indexing, S3B quantization benchmark) with Volume weight caching, 100-item checkpointing, failure isolation, and Gate 1-5 logging.
---

# Runbook: Operaciones Seguras de GPU en Modal

Activa esta skill antes de escribir o lanzar cualquier script de Modal (`smoke_test_modal.py`, `build_index_modal.py`, `benchmark_quantization.py`, `serve_modal_endpoint.py`) en las sesiones `S1B`, `S2B` y `S3B`.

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

> **Regla de mantenimiento:** Registrar aquí imágenes de contenedor probadas, compatibilidad real de `vLLM`/`SGLang`/`transformers 5.x` con PLE de Gemma 4, *throughput* real por GPU, costes medidos y trampas reales de Modal conforme avancen S1B, S2B y S3B.

*(Vacío tras S0 — primera entrada esperada al cerrar S1B / Gates 1–3.)*

