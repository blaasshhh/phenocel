---
name: scientific-release-gate
description: Pre-release scientific, legal, and engineering audit checklist for PhenoCel v0.2.0 (V2-Gate-H): 3-tier licensing & THIRD_PARTY_LICENSES.md, Tara not_measured!=0.0 integrity, hardened MCP token-budget & path-traversal security, air-gapped defaults, Agent Plugins 1.0 & AlphaFold Kinome recipe guardrails, Zero-PyTorch wheel test, and HF Datasets / PyPI publication.
---

# Runbook: Auditoría Pre-Publicación Científica y Legal (`Release Gate v0.2` / `V2-Gate-H`)

Activa esta skill en `V2-S3` (auditoría de packs/licencias), `V2-S7` (MCP endurecido y `Agent Plugins 1.0`) y `V2-S8` (**`V2-Gate-H`**) antes de publicar packs `v0.2` en Hugging Face Datasets, actualizar la documentación pública o publicar `phenocel==0.2.0` en PyPI.

## 1. Trazabilidad 1:1 de Evidencia (Anti-Hype)
- [ ] `benchmarks/results_v0.2.json`, `benchmarks/v2_gate_b3.json` y `benchmarks/v2_gate_f.json` existen, son reproducibles (`--offline` determinista), tienen `0` `NaN`/`Inf` inesperados y `0` rutas locales de usuario.
- [ ] **Cada número** citado en `README.md`, `docs/BENCHMARKS.md`, `skills/phenocel/backtests.md` y reportes coincide **exactamente** con los JSONs congelados. Cero placeholders ni redondeos engañosos.
- [ ] Ninguna tabla reporta Pearson global sobre expresión absoluta como métrica principal (solo PDS, DES / $\Delta$-Pearson y $\Delta$-Spearman sobre LFC/residuo, Top-50 Jaccard/RBO, AUROC en dos escalones sin recortar denominador, Recall@K/Hit@K/MRR).
- [ ] Divulgación simétrica obligatoria frente a `SigCom LINCS` y `ECFP4`, declarando con igual visibilidad dónde lidera el experimento/baseline externo y los límites honestos (brecha de 379 fármacos en Tahoe cubierta con `pack import lincs`, *mRNA knockdown ≠ inhibición TKI*, dominio neuro/cardio débil, resultado exacto de `V2-Gate-B3` `COMPOUND_001`).

## 2. Licencias en 3 Niveles y `THIRD_PARTY_LICENSES.md`
- [ ] `LICENSE` es `Apache-2.0` y `THIRD_PARTY_LICENSES.md` audita **licencia *upstream* original** (no solo tarjeta derivada HF) + atribución para cada dataset y colección funcional.
- [ ] **`100%` de los packs descargados por defecto son estrictamente `commercial_safe`** (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, Dominio Público: `Tahoe-100M`, `Replogle 2022`, `EmeraldBay`, `Open Targets`, `FDA Orange Book`, `HGNC`, `Reactome`, `WikiPathways`, `GO`, `MSigDB Hallmark`, subconjunto TF cero-taint `CC-BY-4.0`, `CellGemma`; `DepMap PRISM 24Q2` queda fuera por defecto como `local_import_only`/`academic_nc`).
- [ ] **CERO contaminación `CC-BY-NC` ni `CC-BY-SA`** en `commercial_safe` (bloqueo verificado contra `Parse 10M PBMC`, `Broad Hub 20200324`, `STATE`, `PIE`, `DrugReflector`, `AlphaFold Kinome`, dumps de `ChEMBL` `CC-BY-SA` y matrices `PROGENy`/`CollecTRI` no verificadas como comerciales).
- [ ] `LINCS L1000` es estrictamente `local_import_only` (`phenocel pack import lincs`); `academic_nc` exige `--allow-non-commercial`.

## 3. Regla de Tara, Abstención, Privacidad *Air-Gapped* y Seguridad MCP
- [ ] **Regla de Tara (`not_measured != 0.0`):** tests verifican que valores faltantes se almacenan/reportan como `NaN`/`not_measured` (`None`), nunca `0.0`, y que no existe sustitución silenciosa de packs/órganos/dosis.
- [ ] **Abstención y Guardrails:** todas las superficies (SDK, CLI, MCP, HTML) muestran RUO, `EvidenceTier`, `LicenseTier`, `ConfidenceStatus` (`Abstain / Low Signal` probado en `GPNMB:up` y `EGFR:down` K562), viabilidad real + Szalai desglosado por indicación, aviso *mRNA ≠ TKI* en Modo C y `ProvenanceBlock` raíz único.
- [ ] **Privacidad *air-gapped*:** test con sockets bloqueados confirma `0` tráfico HTTP saliente por defecto en `search`/`reverse`/`target`/`explain`.
- [ ] **Seguridad y presupuesto de tokens MCP:** `simulate_perturbation` devuelve resumen + `artifact_id` (`<= 4 KB`, nunca `19,720 × 3` crudos); `export_report` rechaza `..`, enlaces simbólicos externos y rutas absolutas fuera de `PHENOCEL_REPORT_DIR`; `explain_match` corre en $O(1)$ en Modos A/B/C; `asyncio.to_thread` activo.
- [ ] **`Agent Plugins 1.0` y Receta `AlphaFold Kinome`:** `skills/phenocel/` supera `sample/ground-truth.yaml` y declara explícitamente los 2 guardrails de `AlphaFold Kinome` (**solo `372` Ser/Thr quinasas [0 tirosina quinasas]** y **externo opt-in `CC BY-NC 4.0` sin redistribución**).

## 4. Higiene de Empaquetado Zero-PyTorch / Zero-DuckDB y CI
1. GitHub Actions CI (`.github/workflows/ci.yml`) en verde incluyendo `tests/sanity/` (*biological sanity gates*), `ruff`, `mypy --strict` y exclusión limpia de `app/` (`frozen-v0.1`).
2. Validar la wheel `uv build` en entorno vacío CPU sin GPU:
   ```powershell
   uv venv .venv-smoke
   uv pip install --python .venv-smoke dist/*.whl
   .venv-smoke\Scripts\python.exe -c "import sys, phenocel as pc; assert not ({'torch','transformers','duckdb','scanpy','anndata','pandas','fastapi'} & set(sys.modules)); print('OK Zero-Heavy-Core', pc.__version__)"
   Remove-Item -Recurse -Force .venv-smoke
   ```
3. Confirmar `0` activos de `app/`/`node_modules`/`.cache/` dentro de `sdist`/`wheel`, `0` secretos/tokens, LF puro (`git diff --stat` == `git diff --stat --ignore-cr-at-eol`), SHA-256 `100%` en HF Datasets `v0.2` y sign-off `APPROVE` (0 `BLOCK`) de **`phenocel-scientific-reviewer`**.

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar aquí hallazgos reales de empaquetado PyPI/`uv build`, licencias, HF Datasets/Spaces, clientes MCP reales y composición con BioMCP / AlphaFold Kinome.

- **S3B (Sanitización de rutas portables y trazabilidad en JSONs versionados):** En Windows, normalizar siempre las rutas en bloques `provenance` de artefactos JSON versionados a formato POSIX relativo o `~/` (`_portable_path_str`) para no exponer `C:\Users\<usuario>` en el repositorio público Apache 2.0, y propagar al JSON versionado todo contador citado en `docs/SESSION_LOG.md`.
- **S3C (Divulgación simétrica anti-hype frente a `SigCom LINCS` y atribución CC-BY 4.0):** Presentar siempre de forma simétrica dónde lidera PhenoCel y dónde lidera el L1000 húmedo, manteniendo atribución explícita CC-BY 4.0 (`CREEDS` Wang et al. 2016), `Open Targets` y `SigCom LINCS`.
- **S4A (Preservación de `zero_shot_OOD` y metadatos químicos para `BioMCP` / HTML):** En salidas combinadas de `simulate_perturbation`, mostrar prominentemente `zero_shot_OOD` y `EvidenceTier="virtual_cell_gpu"` en cabecera, y exponer siempre `smiles_canonical`, `inchikey` y (`v0.2`) `uniprot_ids` para composición directa con `BioMCP` y `AlphaFold Kinome`.
- **S4B (Interoperabilidad en vivo `fastmcp==4.2.6` ↔ `biomcp-python==0.7.3` y comparadores JS en reportes HTML):** Al conectar `fastmcp>=4` contra `uvx --from biomcp-python==0.7.3 biomcp run` (`36` tools), redirigir `stderr` por el `WARNING` Pydantic inocuo de `server/discover`, invocar `biomcp:think` primero, y conservar `inchikey` de PhenoCel ya que `biomcp:drug_getter` (`0.7.3`) omite el literal `InChIKey` en su resumen Markdown. En tablas HTML con ordenación JS sobre métricas opcionales (`-Infinity`), comprobar presencia antes de restar para evitar `NaN`.
- **S5A (Auditoría de marca pre-Gate 6, aislamiento de wheel core y despliegue SPA HF Spaces):** Confirmado `phenocel` libre y publicado en PyPI (`phenocel==0.1.0`), sin colisión biotech (evitar `Phenocell` doble `l` y `PhenoMatch`); mantener `app/` fuera de la wheel Python (`0` fugas en `uv build`).
- **V2-G1 (Auditoría dual de licencias upstream vs derivados en Hugging Face):** Comprobar siempre la licencia *upstream* original de cada dataset público frente a la tarjeta derivada de Hugging Face: `tahoebio/parse-de-rhaister` declara `cc-by-4.0`, pero `Parse 10M PBMC` *upstream* es `CC-BY-NC-4.0` (no redistribuible comercialmente bajo Apache-2.0), al igual que `Broad Hub 20200324` (`Non-Commercial/RUO`); en contraste, `Tahoe-100M` (`CC0-1.0`), `Replogle 2022` (`CC-BY-4.0`), `EmeraldBay` (`CC-BY-4.0`), `CREEDS` (`CC-BY-4.0`) y `Open Targets` (`Apache-2.0`/`CC0`) son comercialmente limpios.
- **V2-S0 (Trampa `OmniPath ?license=commercial` en `CollecTRI` y Figshare `license=None` en `PRISM 24Q2`):** El parámetro `?license=commercial` de OmniPath **NO filtra `CollecTRI`** (`64,516 == 64,516`, mezclando `GEREDB AFL 3.0`, `TRRUST CC-BY-SA` y `LGPLv3`); para `commercial_safe` exigir filtrado arista a arista cero-taint (`CC-BY-4.0`, `414` regulones TF activos / `24,764` aristas, `0` SA/NC/GPL) y verificar manualmente los *DepMap Portal Terms* de `PRISM 24Q2` (API Figshare devuelve `license=None`) antes de congelar `THIRD_PARTY_LICENSES.md` en `V2-S3`.
- **V2-S3 (Verificación directa DepMap/PRISM 24Q2 abril 2026 y `THIRD_PARTY_LICENSES.md`):** Los *DepMap Portal Terms of Use* (revisados el 2 de abril de 2026) prohíben explícitamente el *Commercial Use* y exigen *Continuity of Terms of Use*; `PRISM Repurposing Public 24Q2` (`figshare/25917643`, `license=None` en API) queda clasificado en `THIRD_PARTY_LICENSES.md` como `local_import_only` / `academic_nc` (excluido por defecto de packs `commercial_safe`; `--include-prism-24q2` exige `--allow-non-commercial` y degrada automáticamente el pack a `academic_nc`).
- **V2-S7 (Verificación automática de banderas CLI en `SKILL.md` y contraste `IdBridge` 390 vs AFK 372):** Validar automáticamente mediante `CliRunner` (`--help`) que cada flag citado en `skills/phenocel/SKILL.md` existe en `phenocel.cli` evita deriva silenciosa en recetas agénticas; y en toda documentación de `AlphaFold Kinome` distinguir explícitamente el prefiltro offline `IdBridge` (`390` Ser/Thr `CC-BY-4.0`) de la API externa AFK (`372` Ser/Thr, `0` Tyr, `CC BY-NC 4.0`, HTTP `404 -> not_measured`).
- **V2-S8 (Verificación de firmas Python/MCP en docs públicos y layout `repo_subdir=None` en HF Datasets):** Validar por inspección de firmas (`inspect.signature` / esquema FastMCP) los bloques Quickstart de `README.md` y recetas de `docs/MCP_AND_AGENTS.md` detecta de inmediato kwargs inválidos (`response=` vs posicional, `target_gene=` vs `target_genes=`) y literales `rank_metric` antes de publicar en PyPI; y en HF Datasets usar `repo_subdir=None` (`<pack_id>/<version>/...` bajo tag git `v0.2`) evita copias dobles en disco durante `PackRegistry.ensure_local` y convive limpiamente con `v0.1/`.
