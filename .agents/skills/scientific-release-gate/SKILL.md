---
name: scientific-release-gate
description: Pre-release scientific and engineering audit checklist before publishing PhenoCel indices to Hugging Face Datasets, deploying the Zero-GPU Hugging Face Space, or releasing to PyPI (S3B, S4B, S5 / Gate 6).
---

# Runbook: Auditoría Pre-Publicación Científica (`Release Gate`)

Activa esta skill al cierre de `S3B`, `S4B` y `S5` (Gate 6) antes de publicar artefactos públicos en Hugging Face Datasets, Hugging Face Spaces, GitHub Releases o PyPI.

## 1. Trazabilidad 1:1 de Evidencia (Anti-Hype)
- [ ] `benchmarks/results_v0.1.json` existe, es reproducible y contiene parámetros exactos (`model_id`, `n_repeats`, `concentration_um`, contextos, fecha).
- [ ] **Cada número** citado en `README.md`, tablas de rendimiento, reportes o posts coincide **exactamente** con `benchmarks/results_v0.1.json`. Cero placeholders, cero métricas redondeadas engañosamente.
- [ ] Ninguna tabla reporta Pearson global sobre expresión absoluta como métrica principal (solo PDS, DES / $\Delta$-Pearson y $\Delta$-Spearman sobre LFC, Top-50 Jaccard/RBO, AUROC y Recall@10).
- [ ] Las limitaciones intrínsecas aparecen de forma clara y visible (~49% de señal biológica recuperada por CellGemma, monocultivo *in vitro*, sin ADMET/PK, necesidad de validación experimental).

## 2. Guardrails Obligatorios en Todas las Superficies
Comprueba que **CLI**, **Python API**, **MCP (`phenocel-mcp`)**, **Reporte HTML** y **HF Space** incluyen siempre:
- [ ] Aviso **Research-Use-Only (RUO)** (no diagnóstico ni uso clínico).
- [ ] **`ProvenanceBlock`** completo (`model_id`, `precision` con aviso si está cuantizado, `cell_context`, `decoder`, `n_repeats`, `dose`, `domain_status`: `in_distribution` vs `zero_shot_OOD`).
- [ ] **`ToxicityAlert`** (`viability_stress_score`, Szalai et al.) y `promiscuity_score` visibles (nunca ocultados silenciosamente).
- [ ] En Modo C (`find_target_modulators`), expresión basal de la diana reportada con aviso automático si es ~0 (p. ej. `EGFR` en K562).

## 3. Higiene de Empaquetado Zero-PyTorch (Gate 6)
1. Confirma disponibilidad del nombre (`phenocel` vs `phenocell`) en PyPI y HF Datasets.
2. Ejecuta `uv build` y valida la *wheel* en un entorno virtual **totalmente vacío sin GPU**:
   ```powershell
   uv venv .venv-smoke
   uv pip install --python .venv-smoke dist/*.whl
   .venv-smoke\Scripts\python.exe -c "import sys, phenocel; assert 'torch' not in sys.modules; print('OK Zero-PyTorch')"
   Remove-Item -Recurse -Force .venv-smoke
   ```
3. Verifica que `phenocel --help` y una consulta de humo Zero-GPU funcionan con `< 150 MB` RAM y `< 50 ms` de scoring.

## 4. Higiene de Repositorio Público y Windows
- [ ] `LICENSE` es `Apache-2.0` y todos los datasets/referencias (Broad Drug Repurposing Hub, `google/cellgemma-e4b`) tienen atribución y licencia compatible.
- [ ] Cero credenciales, tokens (`HF_TOKEN`, `MODAL_TOKEN_*`), archivos `.env` o artefactos binarios pesados fuera de `tests/fixtures/`.
- [ ] Revisión CRLF en Windows: `git diff --stat` coincide con `git diff --stat --ignore-cr-at-eol`.
- [ ] Sign-off final con veredicto `APPROVE` (sin `BLOCK`) de **`phenocel-scientific-reviewer`**.

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar aquí hallazgos reales de empaquetado PyPI/`uv build`, despliegue en Hugging Face Datasets/Spaces, comportamiento de clientes MCP reales (T3 Code, Claude Desktop, Cursor) y composición con BioMCP a partir de S4A–S5.

- **S3B (Sanitización de rutas portables y trazabilidad en `benchmarks/results_v0.1.json`):** En Windows, normalizar siempre las rutas en bloques `provenance` de artefactos JSON versionados a formato POSIX relativo o `~/` (`_portable_path_str`) para no exponer `C:\Users\<usuario>` en el repositorio público Apache 2.0, y propagar al JSON versionado todo contador citado en `docs/SESSION_LOG.md` (como `n_params_checked` y `smoke_estimated_gross_usd`).

