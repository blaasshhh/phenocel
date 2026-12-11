---
name: phenocel-executor
description: "Runbook for the Executor thread in T3 Code (Antigravity, Claude Code, Codex). Enforces reading AGENTS.md, DESIGN_DECISIONS_v0.2.md, and SESSION_LOG.md, API verification, mandatory Plan-First approval, specialist delegation, Reviewer #2 audit, biological sanity & Tara checks, SESSION_LOG update, and structured Closing Report without git commit/push."
---

# PhenoCel — Skill de Hilo Ejecutor (Implementación Disciplinada `v0.2`)

Usa esta habilidad cuando operes como **hilo Ejecutor** en cualquiera de las 9 sesiones atómicas de `v0.2.0` (`V2-S0`–`V2-S8`) de PhenoCel.

## 1. Arranque Obligatorio (Antes de Proponer Nada)

1. Lee `AGENTS.md`, `docs/DESIGN_DECISIONS_v0.2.md` y `docs/SESSION_LOG.md` completos (y, si existe, `.cache/model_routing_v0.2.md` para respetar el perfil local de modelos y niveles de razonamiento).
2. Lee el bloque de la sesión asignada en `docs/DEVELOPMENT_PLAN.md` y únicamente las secciones relevantes de `docs/ARCHITECTURE.md`, `docs/SCIENTIFIC_METHODOLOGY.md` y `docs/FUNCTIONAL_SPEC.md`.
3. Activa las skills de apoyo que apliquen a la sesión:
   - `cellgemma-contract-check` si tocas `V2-Gate-B3` (`V2-S0`) o el plugin Capa 3 `predictors/cellgemma/` (`V2-S5`).
   - `modal-batch-ops` si tocas scripts de Modal GPU (`V2-S0` `V2-Gate-B3` o `serve_modal_endpoint.py`).
   - `scientific-release-gate` si tocas licencias, MCP endurecido, `Agent Plugins 1.0`, benchmarks finales o release PyPI/HF (`V2-S3`, `V2-S7`, `V2-S8`).
4. **Verifica APIs reales antes del plan:** nunca adivines firmas ni exports de `pyarrow`, `h5py`, `fastmcp`, `modal`, `rdkit`, `safetensors.numpy` o `transformers 5.x`. Compruébalos en el entorno `uv` (o en el paquete instalado) y anota dónde los verificaste.

## 2. Plan-First Gate (Innegociable)

**NUNCA crees ni edites archivos de código hasta recibir aprobación explícita del Implementation Plan.** Cuando el hilo Arquitecto te lance vía `delegate_task` en Fase 1, tu único entregable es devolver este *Implementation Plan* completo y **terminar tu turno esperando** a que el Arquitecto (tras confirmación humana de Alejandro) te envíe la aprobación en este mismo hilo.

Tu Implementation Plan debe incluir de forma concisa:
1. **Archivos exactos** a crear o modificar (confirmando que `app/` `frozen-v0.1` y la cara pública `v0.1.0` permanecen intactos salvo `V2-S8`).
2. **APIs y versiones verificadas** (con origen/ruta de verificación).
3. **Contratos de `schemas.py` o `docs/` afectados** y estrategia para mantener el DAG `v0.2`, core Zero-PyTorch/Zero-DuckDB, Regla de Tara (`not_measured != 0.0`), licencias 3 niveles y privacidad *air-gapped*.
4. **Delegación a especialistas** según propiedad exclusiva en `AGENTS.md` (`phenocel-bio-math`, `phenocel-inference-gpu`, `phenocel-mcp-platform`, `phenocel-viz-docs`).
5. **Comandos exactos de verificación** (compatibles con Windows PowerShell) y criterios de cierre de Gates si aplica.

Espera aprobación antes de escribir código.

## 3. Ejecución y Auditoría Independiente

1. Mantente estrictamente dentro del alcance de la sesión aprobada. No implementes tareas de sesiones posteriores ni añadas dependencias sin aprobación.
2. Delega por propiedad exclusiva de módulos cuando trabajes con subagentes, ajustando el nivel de razonamiento al tipo de subtarea según `.cache/model_routing_v0.2.md` (si existe): mantén `Standard/Medium` en tareas mecánicas/docs/Ronda 2, `Deep/High` por defecto en código de producción, reserva `Peak/XHigh` exclusivamente para núcleos matemáticos/estadísticos (`V2-S0`, `V2-S4`) y usa modelo `Frontier` independiente para la Ronda 1 de `phenocel-scientific-reviewer` en sesiones críticas (`V2-S0`, `V2-S2`, `V2-S3`, `V2-S4`, `V2-S7`, `V2-S8`) entregándole rutas exactas para evitar bucles exploratorios.
   - **Higiene anti-pérdida ante corte de cuota:** al completar cada hito relevante (subagente terminado, bloque de archivos escrito o checkpoint Modal guardado), anota 1–2 líneas de progreso en `.cache/active_session_handoff.md` (si existe). Si recibes un **Manifiesto de Recuperación Verificado** tras un corte de cuota (`retoma la sesion`), inspecciona los archivos ya escritos en disco en lugar de reescribirlos desde cero y continúa únicamente con los hitos y subagentes pendientes.
3. Antes de dar la sesión por terminada, ejecuta en PowerShell:
   - `uv run --no-sync pytest` (incluyendo `tests/sanity/` desde `V2-S4`)
   - `uv run --no-sync ruff check src/ scripts/ tests/`
   - `uv run --no-sync mypy src/`
   - Comprobación Zero-PyTorch/Zero-DuckDB: `uv run --no-sync python -c "import sys, phenocel; assert 'torch' not in sys.modules and 'duckdb' not in sys.modules"`
   - Comprobación LF puro en archivos tocados (`0` `\r\n`).
4. Lanza una auditoría independiente con **`phenocel-scientific-reviewer`** (solo lectura) sobre los archivos creados/modificados y corrige todos los hallazgos `BLOCK` antes de cerrar.
5. Si cambiaste un contrato público (`schemas.py`, Pack v2, SDK, CLI, MCP o `skills/phenocel/`), actualiza `docs/ARCHITECTURE.md` en la misma sesión.
6. Actualiza `docs/SESSION_LOG.md` con la entrada de la sesión y cualquier Decision Gate cerrado con sus números exactos medidos.
7. **NO ejecutes `git commit` ni `git push`** salvo instrucción expresa de Alejandro.

## 4. Formato Obligatorio del Informe de Cierre

Entrega siempre un informe breve con estas secciones exactas:
1. **Archivos creados / modificados** (rutas relativas).
2. **APIs y versiones verificadas** (y dónde se comprobaron).
3. **Verificaciones ejecutadas** (salida resumida de `pytest`, `tests/sanity/`, `ruff`, `mypy`, Zero-PyTorch/Zero-DuckDB y LF).
4. **Resultado de auditoría (`phenocel-scientific-reviewer`)** y correcciones aplicadas.
5. **Decisiones tomadas por cuenta propia** (si hubo alguna).
6. **Cosas hechas fuera de lo pedido** (debe ser *Ninguna*; si hubo algo, declararlo honestamente).
7. **Desviaciones del DoD o Gates cerrados** (con números medidos exactos).
8. **Riesgos y pendientes para la siguiente sesión** (reflejados también en `docs/SESSION_LOG.md`).
9. **Pasos exactos de validación humana** (en PowerShell / cliente MCP).
10. **Aprendizajes propuestos para las skills** (si la sesión descubrió versiones, patrones o trampas útiles para sesiones futuras).

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Registrar únicamente hechos verificados durante la ejecución (versiones fijadas de `uv`/dependencias, comandos PowerShell comprobados, patrones de test o trampas del arnés).

- **S0 (Windows/Git):** Todos los comandos de verificación deben ejecutarse en PowerShell; `.gitattributes` fija LF y el repositorio usa `git config core.autocrlf input`.
- **S1A (Windows/`uv`/PyTorch efímero):** Con `python 3.9` en `PATH` y múltiples intérpretes instalados, `.python-version = 3.12` estabiliza `uv sync`/`uv run` y `asyncio_default_fixture_loop_scope = "function"` en `pyproject.toml` evita deprecaciones de `pytest-asyncio 1.5.0`. Para contrastar paridad Stage 2 contra PyTorch sin contaminar `.venv` ni `pyproject.toml`, usar `uv run --with torch pytest tests/unit/test_decoder_parity.py -v -s`.
- **S2A (Broad Hub, Open Targets y tests `[batch]` sin contaminar `.venv`):** En Broad Drug Repurposing Hub `20200324`, `repurposing_samples_20200324.txt` envuelve `2,926` campos CXSMILES (`|c:...|`) en comillas dobles RFC-4180 y contiene 2 caracteres `\x0b` (vertical tab) en `vendor_name`: leer por línea física (`for raw_line in handle:`) sin `str.splitlines()` y desempaquetar comillas externas balanceadas por campo. En Open Targets GraphQL v4 (`apiVersion 26.9.0`, sin API key), `EFO_0000311` devuelve `disease: null`; usar `MONDO_0004992` para *cancer*. Para tests que dependen de extras opcionales (`rdkit`) sin tocar `pyproject.toml`, usar `@pytest.mark.skipif(importlib.util.find_spec("rdkit") is None, ...)` en `[dev]` y ejecutarlos completos con `uv run --no-sync --with "rdkit>=2024.3" pytest ...`.
- **S2B (Windows x64 `ctypes` `GetProcessMemoryInfo` Zero-`psutil`):** En Windows 64-bit, omitir `kernel32.GetCurrentProcess.restype = ctypes.c_void_p` y `argtypes` al invocar `psapi.GetProcessMemoryInfo` / `K32GetProcessMemoryInfo` trunca el pseudo-handle `-1` a 32 bits y hace devolver silenciosamente `WorkingSetSize = 0`; declararlos explícitamente y validar `rss_after_mb > 0.0` en tests.
- **S3A (Windows `sqlite3`/`memmap`, Enrichr y `mypy --strict`):** En Windows, `with sqlite3.connect(path) as conn:` no cierra el *handle* (`WinError 32` en `rmtree`): usar siempre `contextlib.closing(sqlite3.connect(...))` + `PRAGMA journal_mode=DELETE` y cerrar `getattr(arr, "_mmap", None).close()` de forma idempotente en `np.memmap`. Enrichr `POST /Enrichr/addList` responde HTTP 200 con `Content-Type: text/html` y cuerpo JSON (`json.loads(resp.text)`), y Europe PMC `lite` solo define `pmid` cuando `source == "MED"`. Bajo `mypy --strict` con `warn_unused_configs = true` y override `["scipy", "scipy.*", "pyarrow", "pyarrow.*"]`, usar `import scipy.sparse as sparse` evita la nota de sección `scipy.*` no usada.
- **S3B (Benchmarks CPU Zero-`pandas`/Zero-`sklearn`, $\tau$ congelado pre-estrato y extras opcionales sin contaminar `.venv`):** En scripts de validación CPU (`scripts/run_benchmarks.py`), vectorizar Spearman, AUROC y MRR con `numpy` + `scipy.stats.rankdata` evita añadir `pandas` o `scikit-learn` y ejecuta matrices `2,759 × 2,759` completas en minutos. Al evaluar estratos de seguridad (`non_toxic_z_le_2`), mantener $\tau$ congelado sobre el catálogo completo y recalcular clases `MoA >= 2` intra-estrato; en todo JSON versionado, sanitizar rutas locales con `_portable_path_str` y validar `0` `NaN`/`Inf`. Al añadir dependencias a extras opcionales (`bitsandbytes` en `[inference-local]`), ejecutar `uv lock` + `uv sync --extra dev` y comprobar con `uv pip list` que `.venv` conserva exactamente sus paquetes ligeros Zero-PyTorch.
- **S3C (`Open Targets 26.09`, `CREEDS`, `SigCom LINCS`, fixtures `--offline` y equidad de guardrails en benchmarks):** En Open Targets GraphQL v4 (`dataVersion 26.09`), `Disease.knownDrugs` fue retirado: usar `Disease.drugAndClinicalCandidates` sobre IDs `MONDO_*` y emparejar primero el nombre primario exacto o sin sufijo de sal (`strip_trailing_salt_words`) antes de `synonyms` para evitar colisiones upstream ChEMBL (p. ej. `DAUNORUBICIN HYDROCHLORIDE` → `doxorubicin`), persistiendo las listas de nombres small-molecule resueltos en el fixture versionado para que `--offline` y `pytest` no dependan de `.cache/`. Para firmas humanas GEO, usar `CREEDS/download/disease_signatures-v1.0.json` con coeficientes `CD` ordenados por `|CD|` (nunca los GMT desordenados de Enrichr). En `SigCom LINCS`, `POST /data-api/api/v1/enrich/ranktwosided` exige `follow_redirects=True` (HTTP `307`), `limit` aplica **por cola** (`limit=40000` recupera los `33,608` compuestos de `l1000_mean_cp`), las firmas con `z-sum == 0.0` exacto se omiten y se imputan a `0.0`, y `LINCS2020/compoundinfo_beta.txt` permite biyección 1:1 por `InChIKey-27`. En benchmarks con filtros de seguridad, nunca eliminar filas del denominador en `AUROC`/`median_rank`: usar ordenamiento en dos escalones `(is_flagged_toxic, tau)`.
- **S4A (`FastMCP 4.2.6`, Starlette ASGI `hmac.compare_digest`, cierre `aclose()` y verificación de wheel core puro):** En Starlette ASGI, los encabezados HTTP se decodifican como `latin-1`, por lo que `hmac.compare_digest(str, str)` lanza `TypeError` (`HTTP 500`) ante tokens Bearer no-ASCII: comparar siempre `.encode("utf-8")` y testear vía `httpx.Headers([(b"authorization", b"Bearer caf\xe9")])`. Cuando un entrypoint síncrono (`main()` / comando Typer) inyecta `PhenoCelService` en `FastMCP.run(...)`, su `finally:` debe ejecutar `asyncio.run(service.aclose())` (con fallback `service.close()` ante `RuntimeError`). Para verificar el aislamiento de extras opcionales (`[mcp]`) mientras `.venv` los tiene instalados, usar `uv run --isolated --no-project --with .` (`35` paquetes core puros).
- **S4B (`uv --no-cache` al añadir subpaquetes nuevos, `Tool.input_schema` en MCP v2 y *here-strings* en PowerShell 5.1):** Al añadir un subpaquete nuevo bajo `src/phenocel/` (p. ej. `src/phenocel/reports/`) sin cambiar `pyproject.toml`, `uv run --isolated --no-project --with .` reutiliza una wheel cacheada antigua y lanza un falso `ModuleNotFoundError`: añadir siempre **`--no-cache`** para reconstruir desde disco. En `fastmcp==4.2.6` (`mcp==2.3.0`), usar `tool.input_schema` en lugar del deprecado `tool.inputSchema`, y en PowerShell 5.1 preferir `@' ... '@ | uv run python -` para scripts inline con comillas dobles.
- **S5A (R3F/Drei `<Html>` z-index, Tailwind v4 `divide-x`, `uppercase` en griego, SPA `no-cache` y `uv run --no-sync`):** En `@react-three/drei`, `<Html>` usa por defecto `zIndexRange={[16777271, 0]}` y se pinta sobre drawers `z-40`/`z-50` y HUD `z-20` salvo que se fije `zIndexRange={[10, 0]}` en cada `<Html>`. En Tailwind v4, `divide-x` con `borderColor` inline en el padre deja los divisores hijos heredando `currentColor`: usar `border-r` explícito en hijos; además `text-transform: uppercase` convierte `τ`/`ρ` en `Τ`/`Ρ` (envolver símbolos griegos en `normal-case` o evitar `uppercase` en etiquetas con `τ`). Al servir SPAs desde `FastAPI`, devolver `FileResponse(index.html, headers={"Cache-Control": "no-cache"})` evita bundles viejos cacheados en navegador, y en Windows con un servidor MCP activo bloqueando `.venv/Scripts/phenocel-mcp.exe`, ejecutar `uv run --no-sync ...` evita `os error 32`. Verificar siempre tanto escritorio (`1440×900`) como móvil (`390×844`).
- **V2-G1 (Deltas lineales Tahoe `cell_eval`, lector `h5py` AnnData legacy y regex MoA con frontera):** En `tahoebio/tahoe-de-rhaister/cell_eval` (`2k` HVGs), los deltas lineales `mean(treated) - mean(control)` tienen correlación de Spearman `0.983` entre `MAD` por gen y expresión basal DMSO: aplicar `col_then_row_zscore` (o migrar a `log2FC` de `pdex`/`PyDESeq2`) antes de `XSum`/`XCos`. Los `.h5ad` de `Replogle 2022` usan formato legacy AnnData 0.1.0 (`var/__categories`) y `rpe1` contiene `253` entradas `+inf` en `ATF3`/`CCL2` que en `v0.2` deben reclasificarse explícitamente a `not_measured` (`NaN` + auditoría, Regla de Tara) al leer con `h5py` sin `scanpy`/`anndata`. En filtros sobre cadenas MoA, nunca usar subcadenas planas como `"egfr"` (captura `"VEGFR inhibitor"`); exigir fronteras de palabra `\b(?:egfr|erbb1)\b` con test de regresión.
- **V2-G2 (Higiene de rutas en tests públicos):** En tests de sanitización de rutas locales para repositorios públicos, nunca codificar nombres de usuario locales literales dentro de `tests/`; derivarlos dinámicamente con `Path.home().name` junto a prefijos genéricos de SO (`C:\`, `Users/`, `/home/`).
- **V2-S1 (`.gitignore` + `hatchling` Parquet, `EC 2.7.10.*` quinasas y guarda `float32` Tara):** Un patrón global `*.parquet` en `.gitignore` excluye activos de datos bajo `src/` tanto de `git` como de la wheel de `hatchling` salvo negación explícita (`!src/phenocel/ids/data/*.parquet`), siempre verificable con `zipfile.ZipFile(whl).namelist()`. Al clasificar quinasas con UniProt `pkinfam.txt` + HGNC `EC 2.7.10.*`, exigir `has_tyr_ec and not has_ser_thr_ec and not in_ser_thr_family` aísla exactamente `WEE1`/`WEE2` sin reclasificar `EIF2AK2`/`MAP3K11`. Al leer tablas DE hacia `float32`, validar `abs(val) <= float(np.finfo(np.float32).max)` antes del cast para evitar `RuntimeWarning` y reclasificar overflows a Tara `NaN`.
- **V2-S2 (`manifest.json` marcador atómico, GCTX 1.0 y `gene_namespace="symbol"`):** Tanto al construir como al descargar packs (`PackBuilder.build` / `PackRegistry.ensure_local`), `manifest.json` debe escribirse o moverse vía `os.replace` estrictamente **AL FINAL** (usando *staging* temporal limpiado en `finally`) tras verificar SHA-256 y tamaño de todos los artefactos; materializarlo antes deja cachés locales permanentemente bloqueadas tras un fallo de red. En `lincs_importer`, usar siempre la convención GCTX 1.0 `(n_cols, n_rows) = (n_sigs, n_genes)` en matrices cuadradas y pasar símbolos canónicos / *fallback* normalizado con `gene_namespace="symbol"` a `PackBuilder.build` para evitar deriva de 4 alias HGNC numéricos/Ensembl bajo `auto`.
