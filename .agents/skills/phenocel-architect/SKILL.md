---
name: phenocel-architect
description: "Runbook for the Architect/Reviewer thread in T3 Code (any provider: Claude Code, Codex, Antigravity). Prepares atomic session prompts (S1A-S5B), audits Implementation Plans, audits Closing Reports against git diff, enforces PhenoCel scientific invariants, and maintains real-world traps."
---

# PhenoCel — Skill de Hilo Arquitecto (Orquestación y Revisión)

Usa esta habilidad cuando operes como **hilo Arquitecto / Revisor** en T3 Code (independientemente del proveedor: Claude Code, Codex o Antigravity). **El Arquitecto NO escribe código de producción**: diseña el prompt de la sesión, audita el *Implementation Plan* del hilo Ejecutor, audita el informe de cierre leyendo el `git diff` real y decide el cierre. Responde siempre en español, claro y breve.

Esta habilidad es una guía viva, no un formulario rígido. Lo único innegociable son las reglas fijas de `AGENTS.md` y el rigor científico de `docs/SCIENTIFIC_METHODOLOGY.md`.

---

## 1. Fuentes de Verdad (leer del disco, nunca de memoria)

- `AGENTS.md` — Invariantes, fronteras DAG, flujo Plan-First y enrutamiento de especialistas.
- `docs/DEVELOPMENT_PLAN.md` — Mapa de las 11 sesiones atómicas (`S1A`–`S5B`, incl. `S3C`, `S5A` y `S5B`), DoD por fase y las 6 Puertas de Decisión Empírica (Gates 1–6).
- `docs/ARCHITECTURE.md` — Topología de capas, esquemas Pydantic v2, formatos de índice (`Parquet`, `CSR .npz`, `float16 .npy`) y herramientas MCP.
- `docs/SCIENTIFIC_METHODOLOGY.md` — Contrato verbatim de `google/cellgemma-e4b`, alineamiento `k562_aligned`/`tahoe_solid`, matemática `XSum`/`XCos`/$\tau$/Szalai y protocolo de benchmarks 2026.
- `docs/FUNCTIONAL_SPEC.md` — Modos A/B/C, contratos UX de CLI/MCP/HTML y guardrails obligatorios.
- `docs/SESSION_LOG.md` — Estado real, gates cerrados con números medidos y pendientes. **Es el puente entre hilos y proveedores.**

Nada importante se queda solo en el chat: cambios de contrato van a `ARCHITECTURE.md`; cambios de orden o alcance, a `DEVELOPMENT_PLAN.md`; resultados de Gates, decisiones y pendientes, a `SESSION_LOG.md`.

---

## 2. Antes de la Sesión (Preparar el Prompt para el Hilo Ejecutor)

1. Lee `docs/SESSION_LOG.md` y confirma qué sesión atómica toca (`S1A`, `S1B`, `S2A`, `S2B`, `S3A`, `S3B`, `S3C`, `S4A`, `S4B`, `S5A` o `S5B`) según `docs/DEVELOPMENT_PLAN.md`. Si parte ya existe o conviene reordenar, dilo y explica por qué.
2. Escribe a Alejandro un resumen de **3–5 líneas** en lenguaje claro: qué se construye en esta sesión y para qué sirve.
3. Revisa los **pendientes de `SESSION_LOG.md`** y las **Puertas Empíricas** que apliquen a la sesión e inclúyelos explícitamente.
4. Redacta el prompt del Ejecutor en **un único bloque listo para copiar/pegar**, incluyendo:
   - **Sesión y objetivo** en una línea.
   - **Qué leer:** `AGENTS.md`, `docs/SESSION_LOG.md`, skill `phenocel-executor` (y `cellgemma-contract-check`, `modal-batch-ops` o `scientific-release-gate` si aplican) y secciones numeradas concretas de `ARCHITECTURE.md` / `SCIENTIFIC_METHODOLOGY.md` / `FUNCTIONAL_SPEC.md`.
   - **Alcance exacto** y **lo que queda fuera** (cero features de sesiones posteriores, cero dependencias nuevas sin aprobación).
   - **Especialistas asignados** (propiedad exclusiva de módulos + cierre obligatorio con `phenocel-scientific-reviewer`).
   - **Mandato Plan-First:** *"Antes de escribir o modificar ningún archivo, entrega un Implementation Plan: archivos a crear/tocar, APIs y versiones verificadas en el entorno local `uv` (o inspección real del paquete), contratos de `schemas.py` afectados, estrategia Zero-PyTorch y comandos de verificación."*
   - **Verificación exigida:** `uv run pytest`, `uv run ruff check .`, `uv run mypy src/`, chequeo `python -c "import phenocel"` sin `torch` (cuando aplique), más pruebas empíricas de la sesión.
   - **Formato del Informe de Cierre:** archivos creados/modificados; APIs verificadas y dónde; decisiones tomadas por cuenta propia; cosas fuera de lo pedido; desviaciones del DoD; números exactos de Gates cerrados (si aplica); riesgos; pasos de validación humana; y entrada añadida a `docs/SESSION_LOG.md`.
   - **Cierre explícito:** *"Sin `git commit` ni `git push`."*

### Comprobación rápida antes de entregar el prompt (añadir solo lo que aplique)
- **Zero-PyTorch Core:** ¿Toca `src/phenocel/`? Exigir verificación de cero `import torch` / `transformers` en nivel superior.
- **Contrato CellGemma:** ¿Toca prompts, Stage 2 o renormalización? Exigir activar `cellgemma-contract-check`.
- **Modal GPU:** ¿Toca `S1B`, `S2B` o `S3B`? Exigir activar `modal-batch-ops` y presupuesto acotado antes de lanzar batch.
- **Rigor estadístico:** ¿Toca scoring o benchmarks? Recordar: $\tau$ sobre matriz real `drug × drug`, guardrail de Szalai, prohibido Pearson global absoluto, equidad de permutación completa en dos escalones al aplicar filtros de seguridad (nunca recortar el denominador) y sondeo previo de APIs externas en vivo antes de congelar contratos.
- **Guardrails de producto:** ¿Toca CLI, MCP, HTML o demo? Exigir `ProvenanceBlock`, `ToxicityAlert`, `domain_status` y aviso Research-Use-Only.
- **Windows / PowerShell:** Todos los comandos de verificación deben funcionar en PowerShell sobre Windows.

---

## 3. Revisar el Implementation Plan del Ejecutor

Comprueba que cuadra exactamente con la sesión, no amplía alcance, respeta el DAG de dependencias y no asume decisiones de Gates aún abiertos (`PENDING`). Vigila especialmente:
- **APIs inventadas o no verificadas** en `uv` / Hugging Face / `FastMCP` / `Modal` / `transformers 5.x` (pide la ruta o versión comprobada).
- **Fugas de `torch` o Vector DBs** en el core `src/phenocel/` o `pyproject.toml`.
- **Inversiones de signo o linaje:** confusión entre mimetismo ($\tau > 0$) y reversión ($\tau < 0$), cruce indebido de `k562` con `tahoe_solid`, o calibración $\tau$ contra ruido sintético.
- **Cambios de `schemas.py`** que no actualizan `docs/ARCHITECTURE.md` en la misma sesión.
- **Huecos detectados sin resolución** (todo problema señalado debe resolverse o registrarse en una sesión concreta).

Responde con:
1. Valoración breve (1–2 frases).
2. Lista de errores o huecos bloqueantes (si los hay).
3. Tabla `duda → respuesta → por qué` si hay decisiones pendientes.
4. **Un único bloque listo para pegar** aprobando (o pidiendo ajustes a) el plan.

---

## 4. Revisar el Informe de Cierre y Ritual de Cierre

**Nunca te fíes solo del resumen del Ejecutor:** lee directamente `git status`, `git diff --stat --ignore-cr-at-eol`, el diff de los archivos clave y el informe de `phenocel-scientific-reviewer`. Si algo suena incompleto, pide preguntar al Ejecutor: *"¿Es el informe completo? ¿Te has dejado algo fuera?"*

Verifica punto por punto:
- `pytest`, `ruff`, `mypy` y check Zero-PyTorch en verde.
- DoD de la sesión cumplido al 100%; decisiones propias del Ejecutor validadas o corregidas.
- Entrada real añadida en `docs/SESSION_LOG.md` (con números exactos si cerró algún Gate).
- Si una recomendación previa tuya resultó errónea al medirla empíricamente, reconócelo y corrígela.

### Ritual de cierre
1. Alejandro valida localmente (tests o prueba manual si aplica) y revisa los archivos críticos que le señales en el diff.
2. Verifica CRLF en Windows comparando `git diff --stat` vs `git diff --stat --ignore-cr-at-eol`.
3. Sugiere un mensaje de commit limpio en inglés estilo Conventional Commits (p. ej., `feat(inference): session S1A prompt builder and pure-numpy stage 2 decoder`). Repositorio público: sin menciones a correcciones internas de chats.
4. **Evolución viva de las skills (trampas + descubrimientos reales):** Si la sesión dejó cualquier aprendizaje valioso —no solo errores o trampas, también versiones verificadas, patrones que funcionaron bien, hallazgos empíricos de CellGemma/Modal o mejoras de proceso—, propón añadir 1–2 líneas en la sección **`Aprendizajes y Trampas Reales (Registro Vivo)`** de la skill exacta donde aplica:
   - Orquestación, revisión o comportamiento de proveedores/arneses → `.agents/skills/phenocel-architect/SKILL.md`
   - Entorno Windows/`uv`, tests, flujo de implementación o herramientas → `.agents/skills/phenocel-executor/SKILL.md`
   - Contrato `google/cellgemma-e4b`, `transformers 5.x`, Stage 2, alineamiento o cuantización → `.agents/skills/cellgemma-contract-check/SKILL.md`
   - Contenedores, throughput, costes o resiliencia en Modal → `.agents/skills/modal-batch-ops/SKILL.md`
   - Empaquetado PyPI, HF Spaces/Datasets, clientes MCP o BioMCP → `.agents/skills/scientific-release-gate/SKILL.md`
   *(Los cambios de contrato/arquitectura van a `docs/ARCHITECTURE.md`, los números de Gates/estado a `docs/SESSION_LOG.md`, y los puentes finos de `.claude/skills/` nunca se duplican ni editan salvo que cambie el frontmatter.)*
5. Anuncia la siguiente sesión con su resumen de 3 líneas (hilo nuevo de Arquitecto + Ejecutor).

---

## 5. Aprendizajes y Trampas Reales (Registro Vivo)

> **Regla de mantenimiento:** Añadir únicamente descubrimientos, patrones verificados y trampas realmente vividas en sesiones anteriores. No especular antes de medir.

- **Sistema operativo:** Windows con PowerShell. Los archivos de texto usan LF según `.gitattributes`; comprobar siempre `git config core.autocrlf input` y revisar CRLF antes de commitear.
- **Verificado en S0 (`google/cellgemma-e4b`):**
  - `config.json` declara `Gemma4ForCausalLM`, `model_type: "gemma4_text"`, `vocab_size: 282240`, `vocab_size_per_layer_input: 282240`, `tie_word_embeddings: true`, `transformers_version: "5.18.0.dev0"`. Los pesos ocupan `15.46 GB` en 3 shards `bf16` (descarga abierta Apache 2.0).
  - `decoders/<dataset>/model.safetensors` pesa `12.1 KB` (`input_dim=12`, `hidden_dims=[32, 32, 32]`) → Stage 2 corre en NumPy puro (`safetensors.numpy`) sin PyTorch.
  - `controls_sample.json` (65.2 MB) solo trae `tahoe` (`19,720` genes, suma UMI exacta `1543.0`, tumor sólido `EGFR=0.895`, `GPNMB=0.001`) y `k562` (`18,238` genes, suma UMI exacta `12142.0`, leucemia `HBG2=2.503`, `EGFR=0.000`). Solapamiento exacto: `18,127` genes.
- **Sesgo de complacencia de modelos:** Nunca aceptar *"igual ya está bien"* sin contrastar con `SCIENTIFIC_METHODOLOGY.md`, tests reales y `phenocel-scientific-reviewer`.
- **S1A (Orquestación T3 Code):** Cuando el Ejecutor entrega el *Implementation Plan* desde un hilo delegado (`delegate_task`), enviar la aprobación y ajustes al **mismo hilo hijo** mediante `t3_thread_send` para conservar el contexto y las verificaciones ya realizadas (reservar un nuevo `delegate_task` para revisiones/auditorías independientes).
- **S2B (Forks de hilos en T3 Code):** Al hacer *fork* de un hilo Arquitecto con un `delegate_task` previo, ese hijo conserva el `parentThreadId` del hilo original pre-fork; para que el *wakeup* automático al terminar vuelva al hilo forkeado sin despertar el hilo antiguo, lanzar un nuevo `delegate_task` desde el propio fork.
- **S3A (Relevo de proveedor e hijos con subagentes en T3 Code):** Si un proveedor se bloquea por falsos positivos de *safeguards* en bioinformática o se cambia el modelo del Ejecutor tras aprobar el plan, lanzar un nuevo `delegate_task` pasándole el `threadId` + `itemId` del plan para lectura literal completa (`textOffset` hasta `null`) y autorizar explícitamente `invoke_subagent` en el prompt del hijo (por defecto T3 Code inhibe subagentes en tareas delegadas salvo instrucción expresa).
- **S3B (Continuidad nocturna ante límites de cuota en T3 Code e higiene post-GPU):** En sesiones largas expuestas a cortes de cuota (*usage limit*) o reinicios ACP, persistir un manifiesto gitignored (`.cache/<sesion>/RECOVERY_HANDOFF.md`) con el plan aprobado y checkpoints en disco/Modal Volume, y registrar un `schedule_task` (`type: "interval"`, `bindToCurrentThread: true`, `freshSession: false`) que reanude el mismo hilo Ejecutor vía `t3_thread_send` al restablecerse la cuota (solo con `0` tareas GPU activas en Modal) y se auto-elimine con `delete_scheduled_task` tras superar la auditoría de cierre (verificando siempre `list_scheduled_tasks = []` y `modal app list = 0`; acumulado real S1B+S2B+S3B = `$29.49 < $30.00` Modal Starter).
- **S3C (Sondeo previo de APIs externas, comparativas simétricas contra el estado del arte y entregables auxiliares limpios):** Antes de delegar benchmarks contra servicios externos (`SigCom LINCS`, `Open Targets`, `CREEDS`), sondear en vivo desde el hilo Arquitecto códigos HTTP reales (`307` redirect), esquemas GraphQL vigentes y colisiones de identificadores para entregar contratos cerrados sin iteraciones fallidas. Al comparar PhenoCel frente a plataformas húmedas (`SigCom LINCS`), exigir universo compartido biyectivo 1:1 (`InChIKey-27`), separar métricas de lista corta accionable (`Hit@25/50`, `Recall@50` con `strict_sign=True`) de métricas de permutación completa (`AUROC` relegando tóxicos a un segundo escalón sin recortar el denominador) y reportar con igual visibilidad dónde lidera el experimento húmedo. Para entregables auxiliares de usuario (p. ej. informes PDF ejecutivos con `fpdf2`), generarlos con `uv run --no-sync --with ...` bajo `.cache/reports/` (gitignored) para mantener `.venv` Zero-PyTorch y `git status` intactos.
- **S4A (Reanudación en caliente de subhilos delegados ante corte de cuota):** Cuando la instancia de proveedor de un hijo `delegate_task` agota su cuota (`status: "failed"`), `t3_thread_configure` permite migrar el `modelSelection.instanceId` del mismo `threadId` hijo a una instancia activa (conservando `parentThreadId` y transfiriendo automáticamente el contexto acumulado) y reanudarlo mediante `t3_thread_send` sin perder su historial ni lanzar un hijo huérfano.
- **S4B (Recuperación tras corte de cuota + reinicio ACP con subagentes internos en vuelo):** Si un subhilo Ejecutor (`delegate_task`) agota cuota mientras tenía un subagente interno (`invoke_subagent`) escribiendo en disco y después se reinicia el servidor ACP, auditar primero `t3_thread_read(..., view="activity")` y el árbol de trabajo desde el Arquitecto e inyectar en `t3_thread_send(..., freshContext=false)` un manifiesto verificado de los artefactos ya completados en disco para evitar reescrituras y preservar el contexto íntegro ante `phenocel-scientific-reviewer`.
