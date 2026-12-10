---
name: scientific-release-gate
description: Pre-release scientific and engineering audit checklist before publishing PhenoCel indices to Hugging Face Datasets, deploying the Zero-GPU Hugging Face Space, or releasing to PyPI (S3B, S4B, S5A, S5B / Gate 6).
---

# Runbook: Auditoría Pre-Publicación Científica (`Release Gate`)

Activa esta skill al cierre de `S3B`, `S3C`, `S4B`, `S5A` y `S5B` (Gate 6) antes de publicar artefactos públicos en Hugging Face Datasets, Hugging Face Spaces, GitHub Releases o PyPI.

## 1. Trazabilidad 1:1 de Evidencia (Anti-Hype)
- [ ] `benchmarks/results_v0.1.json` existe, es reproducible y contiene parámetros exactos (`model_id`, `n_repeats`, `concentration_um`, contextos, fecha).
- [ ] **Cada número** citado en `README.md`, tablas de rendimiento, reportes o posts coincide **exactamente** con `benchmarks/results_v0.1.json`. Cero placeholders, cero métricas redondeadas engañosamente.
- [ ] Ninguna tabla reporta Pearson global sobre expresión absoluta como métrica principal (solo PDS, DES / $\Delta$-Pearson y $\Delta$-Spearman sobre LFC, Top-50 Jaccard/RBO, AUROC y Recall@10).
- [ ] Las limitaciones intrínsecas aparecen de forma clara y visible (~49% de señal biológica recuperada por CellGemma, monocultivo *in vitro*, sin ADMET/PK, necesidad de validación experimental).
- [ ] En comparativas externas contra `SigCom LINCS` (`S3C`), reportar de forma simétrica tanto dónde lidera PhenoCel (`Hit@25/50` clínico en Modo B, `3.0×` `R@50` en catálogo nativo, `AUROC` en leucemias mieloides, menor confusión Szalai a `0.5 uM`, `~65×` menor latencia offline, cobertura K562/`BCR` y *zero-shot* SMILES) como dónde lidera el L1000 experimental (`MRR_best` en Modo A y `AUROC` global en tumores sólidos), aclarando la escala intrínseca compartida `0.5 uM` de Szalai junto a `frac_cytotoxic_moa` externo.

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
3. Verifica que `phenocel --help` y una consulta de humo Zero-GPU funcionan con `< 150 MB` RAM y `< 50 ms` de scoring, y que el artefacto wheel Python no incluye activos frontend (`app/web/`, `node_modules`) ni dependencias de `torch`/`fastapi`.

## 4. Higiene de Repositorio Público y Windows
- [ ] `LICENSE` es `Apache-2.0` y todos los datasets/referencias (`google/cellgemma-e4b`, Broad Drug Repurposing Hub, `CREEDS` CC-BY 4.0, `Open Targets 26.09` y `SigCom LINCS` / `LINCS2020`) tienen atribución explícita y licencia compatible.
- [ ] Cero credenciales, tokens (`HF_TOKEN`, `MODAL_TOKEN_*`), archivos `.env` o artefactos binarios pesados fuera de `tests/fixtures/`.
- [ ] Revisión CRLF en Windows: `git diff --stat` coincide con `git diff --stat --ignore-cr-at-eol`.
- [ ] Sign-off final con veredicto `APPROVE` (sin `BLOCK`) de **`phenocel-scientific-reviewer`**.

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar aquí hallazgos reales de empaquetado PyPI/`uv build`, despliegue en Hugging Face Datasets/Spaces, comportamiento de clientes MCP reales (T3 Code, Claude Desktop, Cursor) y composición con BioMCP a partir de S4A–S5.

- **S3B (Sanitización de rutas portables y trazabilidad en `benchmarks/results_v0.1.json`):** En Windows, normalizar siempre las rutas en bloques `provenance` de artefactos JSON versionados a formato POSIX relativo o `~/` (`_portable_path_str`) para no exponer `C:\Users\<usuario>` en el repositorio público Apache 2.0, y propagar al JSON versionado todo contador citado en `docs/SESSION_LOG.md` (como `n_params_checked` y `smoke_estimated_gross_usd`).
- **S3C (Divulgación simétrica anti-hype frente a `SigCom LINCS` y atribución CC-BY 4.0):** En `README.md`, reportes HTML y HF Space (`S4B`/`S5`), presentar siempre las victorias empíricas de PhenoCel en Modo B (`Hit@25=57.1%`, `Hit@50=71.4%` aprobados / `100.0%` aprobados + Fase 3, `3.0×` `R@50` nativo, `AUROC=0.6593` mieloide y reducción de alertas Szalai `20.6%–21.1% -> 8.0% / 4.0% / 0.0%`) junto a las métricas donde el L1000 húmedo supera al modelo virtual (`MRR_best` `0.2700` vs `0.1430` en Modo A y `AUROC` global `0.5549` vs `0.5053` en tumores sólidos), especificando que la auditoría Szalai `Z > 2.0` se evalúa sobre la escala intrínseca compartida `0.5 uM` complementada con `frac_cytotoxic_moa` externo y manteniendo la atribución CC-BY 4.0 (`CREEDS` Wang et al. 2016), `Open Targets 26.09` y `SigCom LINCS`.
- **S4A (Preservación de `zero_shot_OOD` y metadatos químicos para `BioMCP` / HTML):** En salidas combinadas de `SimulationResponse` (`simulate_perturbation` con `search_index=True`), `prediction.provenance.domain_status` es `zero_shot_OOD` mientras `search_results.provenance` refleja el catálogo indexado (`in_distribution`): en reportes HTML (`S4B`) y demos (`S5`), mostrar prominentemente el estatus `zero_shot_OOD` de la consulta simulada en la cabecera, y exponer siempre `smiles_canonical` e `inchikey` en `CandidateDiagnostic` / `broad_hub_metadata` para composición directa con `BioMCP`.
- **S4B (Interoperabilidad en vivo `fastmcp==4.2.6` ↔ `biomcp-python==0.7.3` y comparadores JS en reportes HTML):** Al conectar `fastmcp>=4` contra `uvx --from biomcp-python==0.7.3 biomcp run` (`36` tools), el sondeo inicial `server/discover` emite un `WARNING` Pydantic inocuo en `stderr` (redirigir `StdioTransport(..., log_file=...)`), `biomcp:think` es el primer paso obligatorio declarado en `biomcp://instructions.md`, y `biomcp:drug_getter` (`0.7.3`) devuelve IDs DrugBank/ChEMBL/PubChem/ChEBI omitiendo el literal `InChIKey` en su resumen Markdown. En tablas HTML autocontenidas con ordenación JS sobre métricas opcionales (`-Infinity` cuando faltan), comprobar presencia antes de restar para evitar `(-Infinity) - (-Infinity) === NaN`.
- **S5A (Auditoría de marca pre-Gate 6, aislamiento de wheel core y despliegue SPA HF Spaces):** Confirmado `phenocel` libre en PyPI (`HTTP 404`) y sin colisión biotech (mientras `Phenocell` con doble `l` colisiona con la biotech comercial *Phenocell / Axol Bioscience* y `PhenoMatch` con *Illumina Emedgene*): mantener `PhenoCel` (`phenocel`) en PyPI, HF Datasets y HF Spaces. En despliegues Docker CPU de `app/api.py`, servir `index.html` con `Cache-Control: no-cache` + CSP `frame-ancestors 'self' https://huggingface.co https://*.hf.space`, y mantener `app/web/dist/` y `node_modules/` fuera de git y de la wheel Python (`0` fugas en `uv build` / `35` paquetes core puros).
- **V2-G1 (Auditoría dual de licencias upstream vs derivados en Hugging Face):** Comprobar siempre la licencia *upstream* original de cada dataset público frente a la tarjeta derivada de Hugging Face: `tahoebio/parse-de-rhaister` declara `cc-by-4.0`, pero `Parse 10M PBMC` *upstream* es `CC-BY-NC-4.0` (no redistribuible comercialmente bajo Apache-2.0), al igual que `Broad Hub 20200324` (`Non-Commercial/RUO`); en contraste, `Tahoe-100M` (`CC0-1.0`), `Replogle 2022` (`CC-BY-4.0`), `CREEDS` (`CC-BY-4.0`) y `Open Targets` (`Apache-2.0`/`CC0`) son comercialmente limpios.

