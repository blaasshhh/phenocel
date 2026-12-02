# PhenoCel — Bitácora de Sesiones y Estado de Gates (`SESSION_LOG.md`)

> **Uso obligatorio:** Al iniciar cualquier sesión (`S1A`–`S5`), lee primero `AGENTS.md`, este archivo y la sección correspondiente de `docs/DEVELOPMENT_PLAN.md`. Al finalizar, registra aquí un bloque conciso con el estado verificado, artefactos creados y métricas reales que cierren cualquier Decision Gate.

---

## Estado Actual de Decision Gates

| Gate | Sesión objetivo | Estado | Decisión cerrada y evidencia medida |
| :--- | :---: | :---: | :--- |
| **Gate 1** (Serving Modal `Gemma4ForCausalLM`) | S1B | `PENDING` | — |
| **Gate 2** (`k562_aligned`: `tahoe` renorm vs `sciplex` y `0.5` vs `1.0 uM`) | S1B | `PENDING` | — |
| **Gate 3** (`max_new_tokens` y `n_repeats`) | S1B | `PENDING` | — |
| **Gate 4** (Conteo exacto Broad Hub + COSMIC/OpenTargets) | S2A | `PENDING` | — |
| **Gate 5** (Cuantización local `bf16` vs `8-bit` vs `4-bit NF4` con PDS/DES/RBO) | S3B | `PENDING` | — |
| **Gate 6** (PyPI `phenocel` vs `phenocell`, HF Datasets y wheel Zero-PyTorch) | S5 | `PENDING` | — |

---

## Historial de Sesiones

### Sesión S0 — Diseño, Verificación de `google/cellgemma-e4b`, Documentación y Equipo de Agentes
- **Fecha:** 2026-12-02
- **Estado:** `DONE`
- **Hallazgos empíricos verificados sobre `google/cellgemma-e4b`:**
  - Pesos: 3 shards `safetensors` = `15.46 GB` en `bfloat16` (`Gemma4ForCausalLM`, `model_type: "gemma4_text"`, `vocab_size: 282240`, `vocab_size_per_layer_input: 282240`, `tie_word_embeddings: true`, `transformers_version: "5.18.0.dev0"`). Acceso abierto Apache 2.0.
  - Decodificadores Stage 2 (`decoders/`): 13 datasets (`tahoe`, `l1000`, `emeraldbay`, `sciplex`, `hepg2`, `jurkat`, `k562`, `rpe1`, `norman`, `vcc`, `parse`, `dong`, `tisch`), `input_dim=12`, `hidden_dims=[32, 32, 32]`, `12.1 KB` por archivo `model.safetensors` → viable en NumPy puro (`safetensors.numpy`) sin PyTorch en el core.
  - `controls_sample.json` (65.2 MB): contiene únicamente `tahoe` (19.720 genes, 100 células, suma UMI exacta `1543.0`, tumor sólido `EGFR=0.895`, `GPNMB=0.001`) y `k562` (18.238 genes, 100 células, suma UMI exacta `12142.0`, leucemia `HBG2=2.503`, `MYC=1.364`, `EGFR=0.000`). Solapamiento exacto: `18.127` genes (99.4% de K562).
- **Artefactos creados:**
  - `AGENTS.md`, `CLAUDE.md` (puente `@AGENTS.md`), `.gitattributes` (LF estricto), `.gitignore`
  - `docs/FUNCTIONAL_SPEC.md`, `docs/ARCHITECTURE.md`, `docs/SCIENTIFIC_METHODOLOGY.md`, `docs/DEVELOPMENT_PLAN.md`, `docs/SESSION_LOG.md`
  - Plugin de workspace `.agents/plugins/phenocel-team/` (`plugin.json` + 5 subagentes especialistas: `phenocel-inference-gpu`, `phenocel-bio-math`, `phenocel-mcp-platform`, `phenocel-viz-docs`, `phenocel-scientific-reviewer`)
  - 5 skills canónicas multi-proveedor en `.agents/skills/` (`phenocel-architect`, `phenocel-executor`, `cellgemma-contract-check`, `modal-batch-ops`, `scientific-release-gate`)
  - Puentes finos sin duplicación para Claude Code en `.claude/skills/` y `.claude/agents/`
- **Siguiente sesión:** **S1A — Cimientos Zero-GPU & Stage 2 NumPy** (`pyproject.toml`, `schemas.py` base, `prompt_builder.py`, `decoder_numpy.py`, `tests/unit/test_prompt_contract.py`, `tests/unit/test_decoder_parity.py`).

### Sesión S1A — Cimientos Zero-GPU & Stage 2 NumPy
- **Fecha:** 2026-12-02
- **Estado:** `DONE`
- **Agentes ejecutados:** `phenocel-mcp-platform`, `phenocel-inference-gpu`, `phenocel-scientific-reviewer` (auditoría independiente de solo lectura: `PASS WITH MINOR NOTES`, 0 `BLOCK`, 4 `WARN` resueltos en la misma sesión).
- **Archivos creados / modificados:**
  - Scaffold & licencia: `pyproject.toml` (core Zero-PyTorch, extras `[mcp]`, `[inference-local]`, `[batch]`, `[ui]`, `[dev]`, `[project.scripts]` diferido a S4A), `.python-version` (`3.12`), `LICENSE` (Apache 2.0), `uv.lock`.
  - Código core: `src/phenocel/__init__.py`, `src/phenocel/schemas.py` (5 modelos Pydantic v2 con `ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)` conciliando `ARCHITECTURE.md` §3.1 y `FUNCTIONAL_SPEC.md` §5.1–§5.2), `src/phenocel/inference/__init__.py`, `src/phenocel/inference/prompt_builder.py`, `src/phenocel/inference/decoder_numpy.py`.
  - Fixtures Apache 2.0 (`google/cellgemma-e4b` rev `6212145e0131d3744171739ea5232afc6aaa7c76`): `tests/fixtures/decoders/{tahoe,k562}/{config.json,model.safetensors}` (`12,100` bytes c/u), `tests/fixtures/decoders/PROVENANCE.json`, `tests/fixtures/decoder_oracle_outputs.json`.
  - Suite unitaria: `tests/unit/test_prompt_contract.py`, `tests/unit/test_decoder_parity.py`.
  - Documentación sincronizada: `docs/ARCHITECTURE.md` (§3.1 y §3.2.2), `docs/SESSION_LOG.md`.
- **Verificaciones ejecutadas (Windows PowerShell, CPython 3.12.10, `uv 0.11.18`):**
  - `uv sync --extra dev` + `uv pip list`: 46 paquetes instalados, **cero `torch` y cero `transformers`** en `.venv`.
  - `uv run pytest -v`: **45 passed, 2 skipped** (`@pytest.mark.torch_oracle`, cero warnings).
  - `uv run --with torch pytest tests/unit/test_decoder_parity.py -v -s`: **22 passed, 0 skipped** (PyTorch `2.15.0+cpu` efímero); error máximo absoluto medido: **`tahoe = 7.749e-07`**, **`k562 = 1.192e-06`** (`< 1e-5`, `atol=1e-5, rtol=1e-5`).
  - `uv run ruff check .`: `All checks passed!`.
  - `uv run mypy src/`: `Success: no issues found in 5 source files` (`strict = true`).
  - Check Zero-PyTorch en runtime y escaneo LF: `import phenocel` sin `torch`/`transformers` y 0 archivos con `\r\n` (CRLF).
- **Gates cerrados / números medidos:** Ningún Decision Gate (Gates 1–6 permanecen `PENDING`, tal como corresponde a S1A). Hallazgos verificados sobre `google/cellgemma-e4b` (`6212145e0131d3744171739ea5232afc6aaa7c76`): `model.safetensors` (`12,100` B) duplica `bn0.*` en `mlp.0.*` (aplicación única con `bn_eps=1e-5`); `kg_sentences.json` (`19,881` genes) prefija cada entrada con `{GENE}\n`.
- **Riesgos / pendientes para la siguiente sesión (S1B):**
  - En `tests/fixtures/decoder_oracle_outputs.json`, los pesos oficiales de `k562/model.safetensors` producen deltas con signo invertido sobre listas sintéticas minúsculas (`len(up)=3`, OOD frente a longitudes reales de K562 a 12.142 UMIs); verificar explícitamente los signos reconstruidos de `k562` sobre generaciones reales de Stage 1 durante el piloto de **S1B** (Gate 2).
  - El límite exacto `(raw_x == 0.0, ctrl == 1e-6)` reproduce `NaN` 1:1 con el PyTorch oficial de Google (`x >= 0` en `ctrl_safe` vs `x > 0` en `where`); mantener esa equivalencia y anotar el matiz en `docs/SCIENTIFIC_METHODOLOGY.md` §1.1 y `$cellgemma-contract-check` cuando se actualicen.
- **Siguiente sesión:** **S1B — Volumen Modal + `scripts/smoke_test_modal.py`** (cerrar **Gates 1, 2 y 3** en Modal GPU).

---

<!-- Plantilla para futuras sesiones:
### Sesión SXX — <Título>
- **Fecha:** YYYY-MM-DD
- **Estado:** `DONE` | `PARTIAL`
- **Agentes ejecutados:** ...
- **Archivos creados / modificados:** ...
- **Verificaciones ejecutadas:** (`uv run pytest`, `ruff`, `mypy`, Zero-PyTorch import check)
- **Gates cerrados / números medidos:** ...
- **Riesgos / pendientes para la siguiente sesión:** ...
-->
