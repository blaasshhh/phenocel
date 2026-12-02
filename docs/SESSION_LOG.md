# PhenoCel — Bitácora de Sesiones y Estado de Gates (`SESSION_LOG.md`)

> **Uso obligatorio:** Al iniciar cualquier sesión (`S1A`–`S5`), lee primero `AGENTS.md`, este archivo y la sección correspondiente de `docs/DEVELOPMENT_PLAN.md`. Al finalizar, registra aquí un bloque conciso con el estado verificado, artefactos creados y métricas reales que cierren cualquier Decision Gate.

---

## Estado Actual de Decision Gates

| Gate | Sesión objetivo | Estado | Decisión cerrada y evidencia medida |
| :--- | :---: | :---: | :--- |
| **Gate 1** (Serving Modal `Gemma4ForCausalLM`) | S1B | `CLOSED` | **`vllm==0.34.0`** (`transformers==5.22.2`, `torch==2.14.0+cu130`) en `NVIDIA L40S`: `99.995%` sintaxis / `99.990%` vocabulario válidos, coherente con `transformers==5.25.0` (`length_ratio=1.126`, `|Δup_frac|=0.040`), **`268.3 tok/s` (`4.01 perts/min`)** en Gate 1 (5.7× vs `transformers` `47.2 tok/s`) y **`837.3 tok/s` (`8.80 perts/min`)** en batch continuo de 32 (240/240 tareas, `1,369,532` tokens en `1,635.6 s`). `sglang==1.0.0` (`transformers==5.19.0`) falló en init (`AmbiguousGlobalPerLayerAttributeError: 'head_dim'`). |
| **Gate 2** (`k562_aligned`: `tahoe` renorm vs `sciplex` y `0.5` vs `1.0 uM`) | S1B | `CLOSED` | **`tahoe_renorm` (`12142.0 -> 1543.0` UMIs sobre 18,127 genes compartidos, 99.87% masa UMI) @ `0.5 uM`**: Stage 1 `XSum` `MRR_3_pairs=0.3056` (`MRR_4_queries=0.3958`; `ABL1->Imatinib #1`, `BCR->Imatinib #3`, `HDAC1->Vorinostat #8`, `MTOR->Everolimus #8`) vs `sciplex_renorm@0.5uM` (`1000.0` UMIs calibrados: `MRR_3_pairs=0.3056`, `MRR_4_queries=0.3750`) y `1.0 uM` (`0.1739`/`0.1933`). Sin citotoxicidad anómala en distractores (`raw_cos=0.0289`, pooled Szalai `Z=0.909`). Signos `k562/model.safetensors` verificados coherentes en distribución (`rank<50`: `92.4%` `+GENE>0`, `85.7%` `-GENE<0`; `rank<150`: `82.0%`/`84.0%`). |
| **Gate 3** (`max_new_tokens` y `n_repeats`) | S1B | `CLOSED` | **`max_new_tokens=4096`** y **`n_repeats=5`**: 136/240 (56.7%) secuencias entraron en bucles de repetición hasta `8192` (censurando P99; `eos_only` `n=104`: `P50=1926`, `P95=5845`, `tahoe_native max=3579`). Ablación demuestra que `4096` conserva `Top-50 RBO_0.9=0.9945`, `Top-150 Jaccard=0.9911` y `w_bar Pearson=0.9196` reduciendo a la mitad el cómputo de cola. En estabilidad `n=1,3,5` vs `n=10` (6 perturbaciones), `n=3` no alcanza `0.85` fuera de muestra disjunto (`3v7`: `w_bar Pearson=0.825`, `RBO@50=0.338`; inclusivo `Pearson=0.915`, `RBO@50=0.521`), fijándose `n_repeats=5` (inclusivo `Pearson=0.960`, `Spearman=0.917`, disjunto `5v5` `Pearson=0.846`). |
| **Gate 4** (Conteo exacto Broad Hub + COSMIC/OpenTargets) | S2A | `CLOSED` | **2,763 fármacos** (`2,759 core_clinical` [`2,315 Launched` + `444 Phase 3`] + `4 benchmark_anchor` [`JQ1-(+)`, `OTX015`, `NVP-AUY922`, `barasertib`]; `2,548` con MoA; `312` clases MoA exactas / `332` atómicas `>=2`, `113` exactas / `144` atómicas `>=5` en `core_clinical`; `67` retenidos vía fallback `qc_incompatible=True`; `drug_{27char_inchikey}`) y **428 genes CRISPRi** (Open Targets `MONDO_0004992` top-500 + Broad `core_clinical >=2` fármacos + 14 Benchmark 2; cero archivos COSMIC propietarios; umbral K562 `mean>=0.10`, `frac>=0.20`). **100%** controles positivos (20/20 Benchmark 2 fármacos, 3/3 `EGFR` smoke, 15/15 piloto S1B, 14/14 genes K562) y **100/100** células K562 con invariancia ordinal `Source:`. **Decisión S2B cerrada:** ir a máxima potencia sin recortes con **`all_curated` (`2,763` fármacos + `428` CRISPR = `5,954` perts) × `n_repeats=5`** (`29,770` gens, `~$57.92` brutos / `~$28` netos tras Starter a `837.33 tok/s`, optimizando batch size vLLM `> 32` en L40S sin pérdida de fidelidad). |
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

### Sesión S1B — Volumen Modal + `scripts/smoke_test_modal.py` (Cierre de Gates 1, 2 y 3)
- **Fecha:** 2026-12-02
- **Estado:** `DONE`
- **Agentes ejecutados:** `phenocel-bio-math`, `phenocel-inference-gpu`, `phenocel-scientific-reviewer` (auditoría independiente de solo lectura: `PASS WITH MINOR NOTES`, 0 `BLOCK`, `WARN` de trazabilidad y transparencia resueltos en la misma sesión).
- **Archivos creados / modificados:**
  - `scripts/smoke_test_modal.py` (etapas progresivas `--stage cache | gate1 | gate2_3 | analyze`, soporte offline `--input-dir`, Volumes `phenocel-hf-cache` y `phenocel-index-staging`, 4 sub-Apps aisladas en Modal 1.7.0, pre-tokenización única sin doble `<bos>`, left-padding en `transformers`, checkpointing incremental cada 32 tareas con `resume=True`, cero `modal.Secret`, cero imports top-level de `torch`/`transformers`/`modal`).
  - `tests/unit/test_smoke_test_helpers.py` (16 suites unitarias 100% Zero-GPU / Zero-Modal cubriendo renormalización UMI + invariancia ordinal, validez Stage 1, Szalai pooled, MRR 3-pares/4-queries sin doble peso, desempate `0.5 uM`, signos `k562`, `max_new_tokens`, estabilidad inclusiva + disjunta y pre-tokenización).
  - `benchmarks/s1b_gates_1_2_3.json` (resumen estructurado compacto con todos los números empíricos de Gates 1, 2 y 3 y constantes UMI explícitas: `tahoe=1543.0`, `k562=12142.0`, `sciplex=1000.0`).
  - `docs/SESSION_LOG.md` (actualización de tabla de Gates y registro de cierre S1B).
- **Verificaciones ejecutadas (Windows PowerShell, CPython 3.12.10, `uv 0.11.18`, Modal `1.7.0`):**
  - `uv run pytest -v`: **61 passed, 2 skipped** (`@pytest.mark.torch_oracle`, cero warnings).
  - `uv run ruff check .`: `All checks passed!`.
  - `uv run mypy src/`: `Success: no issues found in 5 source files`.
  - Check Zero-PyTorch en local: `import phenocel` sin `torch`/`transformers`/`modal` y `uv pip list` limpio (46 paquetes, cero `torch`/`transformers`/`modal`).
  - Ejecución real en Modal (`NVIDIA L40S`, 48 GB VRAM): `--stage cache` (`66.3 s` CPU, 0 GPU s, 3 shards = `14.534 GiB` en `phenocel-hf-cache`), `--stage gate1` (10 prompts × 3 motores aislados), `--stage gate2_3 --engine vllm` (240/240 generaciones, 0 errores, reanudación validada desde checkpoint `96/240` → `240/240`), `--stage analyze` validado tanto vía `modal run` como offline en CPU.
  - Duración GPU y coste aproximado (L40S ~$1.95/h): pipeline limpio ~52 min L40S (~$1.69); total acumulado S1B incluyendo intento inicial pre-parche `TorchVersion` ~67 min L40S (~$2.18, muy por debajo del tope <$4).
- **Gates cerrados / números medidos:**
  - **Gate 1 (`CLOSED`):** Ganador **`vllm==0.34.0`** (`transformers==5.22.2`, `torch==2.14.0+cu130`). En Gate 1 (10 prompts): `syntax_valid=99.995%`, `vocab_valid=99.990%`, `coherence_vs_reference` (`length_ratio=1.126`, `|Δup_frac|=0.040`), `load=146.33 s`, `gen=149.65 s`, **`268.31 tok/s`**, **`4.01 perts/min`** (en Gate 2–3 batch 32 sobre las 240/240 tareas: **`837.33 tok/s`**, **`8.80 perts/min`**, `1,369,532` tokens en `1,635.59 s`, 0 errores). Referencia `transformers==5.25.0` (`torch==2.15.0+cu132`): `syntax_valid=99.978%`, `vocab_valid=99.978%`, `load=10.06 s`, `gen=755.05 s`, `47.22 tok/s`, `0.79 perts/min`. `sglang==1.0.0` (`transformers==5.19.0`, `torch==2.14.1`): imagen compilada, fallo en inicialización por `AmbiguousGlobalPerLayerAttributeError: 'head_dim'` en `sglang/srt/hf_transformers/config.py:267`.
  - **Gate 2 (`CLOSED`):** Ganador **`tahoe_renorm @ 0.5 uM`** (`12142.0 -> 1543.0` UMIs, 18,127 genes compartidos, 99.87% masa UMI). Stage 1 `XSum`: `ABL1->Imatinib=#1`, `BCR->Imatinib=#3`, `HDAC1->Vorinostat=#8`, `MTOR->Everolimus=#8` → `MRR_3_pairs=0.3056` (`MRR_3_best=0.4167`, `MRR_4_queries=0.3958`); Stage 1 `XCos` idéntico (`0.3056`/`0.3958`); Stage 2 `XSum` (`0.2859`/`0.3811`, `ABL1=#1`, `BCR=#3`). Comparativa honesta: `sciplex_renorm@0.5uM` (`SCIPLEX_TARGET_UMI=1000.0` calibrado por `bn0.running_mean[12]=0.1482` vs `tahoe=0.2198` y `k562=0.7734`; 17,464 genes, 96.81% masa UMI) empata exactamente en `XSum MRR_3_pairs=0.3056` con menor `MRR_4_queries=0.3750` (`ABL1=#1`, `BCR=#6`, `HDAC1=#12`, `MTOR=#4`), aunque supera ligeramente en métricas secundarias (`XCos MRR_3=0.3194`, `MRR_3_best=0.4444`); el desempate selecciona `tahoe_renorm@0.5uM` por mayor `MRR_4_queries` (`2/4` vs `1/4` Top-3), mayor cobertura génica/UMI (`99.87%` vs `96.81%`), escala exacta verificada (`1543.0`) y mayor generalización *Unseen Cell Line* de `tahoe` (`0.73` vs `0.23–0.28`). A `1.0 uM` ambos caen (`tahoe`: `0.1739`/`MRR_4=0.1596`; `sciplex`: `0.1933`/`MRR_4=0.1887`). Guardrail Szalai agrupado (*pooled*): todos los contextos tienen `raw_cosine` mínimo (`0.021–0.029`) y `distractor_mean_z < 1.0` (`tahoe_renorm@0.5uM`: `raw_cos=0.0289`, `mean_z=0.909`).
  - **Auditoría de signos `k562/model.safetensors` (pendiente S1A CERRADO):** Sobre las 26 generaciones reales de Stage 1 CRISPRi en K562 (`mean_n_up=986.5`, `mean_n_down=1198.6`), en distribución NO hay inversión de signos: `rank<50` = **`92.4%`** `+GENE > 0` (`mean=+0.358`) y **`85.7%`** `-GENE < 0` (`mean=-0.421`, global `89.0%`); `rank<150` = **`82.0%`** / **`84.0%`** (global `83.0%`); la cola lejana (`rank>=500`) converge a `~0.0` (`overall=52.0%`).
  - **Gate 3 (`CLOSED`):** **`max_new_tokens=4096`** y **`n_repeats=5`**. El 56.7% (`136/240`) de las generaciones sin truncar alcanzó `8192` tokens por bucles repetitivos de cola (`unique/total` hasta `0.130`), censurando P99 en `8192`. En terminaciones limpias `<turn|>` (`n=104`): `P50=1926`, `P95=5845`, `P99=7889` (`tahoe_native max=3579`, `k562_crispr max=5837`). La ablación de truncado demuestra que `max_new_tokens=4096` conserva `Top-50 RBO_0.9=0.9945`, `Top-150 Jaccard=0.9911` y `w_bar Pearson=0.9196` mientras recorta a la mitad el tiempo de GPU en bucles de cola. Para `n_repeats` (6 perturbaciones × 10 células): `n=3` logra `w_bar Pearson=0.915` inclusivo pero solo `0.825` (<0.85) disjunto `3v7` (`Top-50 RBO=0.521` inc / `0.338` dis), mientras `n=5` sube a `Pearson=0.960` inc / `0.846` dis (`Spearman=0.917` inc, `Top-150 Jaccard=0.727` inc) → se fija `n_repeats=5` (con `n_repeats=3` documentado como alternativa económica si Gate 4 superara presupuesto).
- **Riesgos / aprendizajes reales para siguientes sesiones (`S2A`/`S2B`/`S3A`/`S4A`):**
  - **Trampa Modal Zero-PyTorch (`TorchVersion`):** Nunca devolver `torch.__version__` sin `str(...)` desde funciones remotas de Modal hacia un host sin `torch` (provoca `DeserializationError`); pasar siempre el payload remoto por `json.loads(json.dumps(...))`.
  - **Redondeo float32 `-1.455e-11` en Stage 2:** En `NumPyExpressionDecoder.reconstruct()`, `baseline + delta` puede producir `-1.455e-11` (1 ULP bajo `0.0` en `float32`). En S3A/S4A, al poblar `PerturbationPrediction.predicted_expr` (validador estricto `>= 0.0`), aplicar clamp defensivo `np.maximum(0.0, predicted_expr)` sin alterar la paridad de `decoder_numpy.py`.
  - **Bucles de cola en Stage 1 a `temperature=0.7`:** En S2B (`build_index_modal.py`), fijar `max_new_tokens=4096` y desduplicar `(up, down)` por primer rango antes de **ambos** Stage 1 (`stage1_to_weighted_vector`) y Stage 2 (`NumPyExpressionDecoder.reconstruct()`) para evitar que repeticiones de cola sobrescriban los deltas de mayor rango.
  - **Señal de `Vorinostat`/`Everolimus` en piloto pequeño (15 fármacos, 3 células):** En el piloto crudo sin calibración $\tau$ (que requiere la matriz `drug × drug` de S2B/S3A), `ABL1`/`BCR↔Imatinib` ya recupera `#1/#3`, mientras `HDAC1↔Vorinostat` (`#8`) y `MTOR↔Everolimus` (`#8`) se beneficiarán de `n_repeats=5` y calibración empírica $\tau$ en Benchmark 2 (S3B).
- **Siguiente sesión:** **S2A — `src/phenocel/index/alignment.py` + `scripts/curate_catalogs.py`** (cerrar **Gate 4** en CPU local).

### Sesión S2A — `src/phenocel/index/alignment.py` + `scripts/curate_catalogs.py` (Cierre de Gate 4)
- **Fecha:** 2026-12-02
- **Estado:** `DONE`
- **Agentes ejecutados:** `phenocel-bio-math`, `phenocel-scientific-reviewer` (auditoría independiente de solo lectura: `PASS WITH MINOR NOTES`, 0 `BLOCK`, 2 `WARN` y 4 `NOTE`; notas de trazabilidad S2B, parser GraphQL y guardia AST de imports relativos resueltas en la misma sesión).
- **Archivos creados / modificados:**
  - Core Zero-PyTorch / DAG estricto: `src/phenocel/index/__init__.py`, `src/phenocel/index/alignment.py` (constantes UMI/gen verificadas, `GeneAlignmentMap`, `ControlsDataset`, `GeneBasalStats`, `renormalize_expression_to_umi` 1D/2D `float64 -> float32`, `rank_top_expressed_genes` y `verify_source_ordinal_invariance` en NumPy puro sin importar `phenocel.inference`, `load_controls_sample`, `compute_gene_basal_stats`, `select_control_cell_indices`).
  - Curación CPU local: `scripts/curate_catalogs.py` (parser defensivo TSV de Broad Hub con desempaquetado RFC-4180 para CXSMILES y auditoría de filas malformadas, RDKit diferido solo en funciones químicas, PyArrow ZSTD sin `pandas`, fallback determinista de muestras `qc_incompatible=="0"` primero, IDs únicos `drug_{inchikey_27}`, desempate determinista por InChIKey, política explícita `benchmark_anchor`, fuentes abiertas Apache-2.0 Open Targets `MONDO_0004992` + Broad + Benchmark 2 + `--cosmic-file` opcional, validación `kg_sentences` 1:1 con `prompt_builder._lookup_kg_sentence`, modo `--offline`).
  - Artefactos congelados gitignored en `.cache/catalogs/v0.1/` (SHA-256 idénticos entre corrida online y `--offline`):
    - `catalog_drugs_v0.1.parquet`: `2,763` filas (`294,923` B, SHA-256 `866c96f4005adda20992c8c594cd92650bf4960462ad161a544e205c432b86c9`).
    - `catalog_crispr_v0.1.parquet`: `428` filas (`33,808` B, SHA-256 `b7103f228b95699240de18e0a505b2441eae2dd7add97e761510c106ad53dfd1`).
    - `skipped_entries.jsonl`: `838` entradas auditadas (`200,198` B, SHA-256 `341f79a44adf6513b7f6a6caa09da49b5e452b24e98c30693e6e4c94b0f3c476`).
  - Resumen auditable versionado: `benchmarks/s2a_gate4_catalog_summary.json`.
  - Suite unitaria: `tests/unit/test_alignment.py` (9 tests: renormalización 1D/2D, paridad 1:1 contra `format_top_genes`, bordes, AST DAG incluyendo imports relativos, 100/100 K562 real), `tests/unit/test_curate_catalogs.py` (9 tests: 5 sin RDKit + 4 RDKit con `skipif`, incluyendo estereoisómeros Dexamethasone/Betamethasone, CXSMILES RFC-4180, desalado, macrólidos/Boro/Hydroxyurea, fallback de muestras, desempate InChIKey y reproducibilidad SHA-256).
  - Bitácora actualizada: `docs/SESSION_LOG.md` (`pyproject.toml`, `schemas.py` y `smoke_test_modal.py` intactos).
- **Verificaciones ejecutadas (Windows PowerShell, CPython 3.12.10, `uv`, `rdkit==2026.9.3` efímero, `pyarrow==26.0.1`):**
  - `uv run --no-sync --with "rdkit>=2024.3" python scripts/curate_catalogs.py` + repetición `--offline`: SHA-256 idénticos al byte en los 3 artefactos (`DRUGS_SHA_MATCH=True`, `CRISPR_SHA_MATCH=True`, `SKIPPED_SHA_MATCH=True`).
  - `uv run pytest -v`: **75 passed, 6 skipped** (2 `@pytest.mark.torch_oracle` + 4 RDKit `skipif` en entorno base `[dev]`, cero warnings).
  - `uv run --no-sync --with "rdkit>=2024.3" pytest tests/unit/test_alignment.py tests/unit/test_curate_catalogs.py -v`: **18 passed, 0 skipped**.
  - `uv run ruff check .`: `All checks passed!`.
  - `uv run mypy src/`: `Success: no issues found in 7 source files` (`strict = true`).
  - Runtime Zero-PyTorch/Zero-RDKit/Zero-Pandas + AST DAG + LF check: **PASS** (`ZERO_TORCH_RDKIT_PANDAS_OK=True`, `LF_ONLY_OK=True`, `.venv` intacto con 46 paquetes).
- **Gates cerrados / números medidos:**
  - **Gate 4 (`CLOSED`):**
    - Fármacos (`2,889` candidatos → **`2,763`** retenidos, `126` descartados/fusionados): `2,759 core_clinical` (`2,315 Launched` + `444 Phase 3`) + `4 benchmark_anchor` (`JQ1-(+)`, `OTX015`, `NVP-AUY922`, `barasertib`); `2,548` con `moa`, `215` sin `moa`, `67` retenidos con `qc_incompatible=True`. Descartes: `44` `mw_out_of_range`, `40` `disallowed_element:*`, `19` `duplicate_inchikey`, `14` `invalid_smiles`, `6` `inorganic_no_carbon`, `3` `too_few_heavy_atoms`.
    - Clases MoA (`core_clinical` / `all_curated`): `exact_moa` = **`312` / `314`** (`>=2`), **`113` / `113`** (`>=5`); `atomic_moa_list` = **`332` / `334`** (`>=2`), **`144` / `144`** (`>=5`).
    - Genes CRISPRi (`1,140` candidatos → **`428`** retenidos, `712` descartados): fuentes abiertas Open Targets `MONDO_0004992` (`apiVersion 26.9.0`, `dataVersion 26.09`, `291` retenidos) + Broad `core_clinical >=2` fármacos (`188` retenidos) + 14 Benchmark 2 (`14/14`); descartados `653` por expresión K562, `48` fuera de `k562`, `8` sin entrada KG, `3` con entrada KG inválida (`OPRK1`, `VDR`, `VEGFA`).
    - Controles positivos: **100%** (20/20 fármacos Benchmark 2 K562, 3/3 `EGFR` `tahoe_solid`, 15/15 piloto S1B, 14/14 genes K562).
    - Alineamiento real `k562 -> tahoe`: **100/100** células K562 pasan invariancia ordinal `Source:` top-1000 (`18,127` genes compartidos, masa UMI retenida media `99.869%`, sumas UMI renormalizadas `[1542.99998, 1543.00002]`).
    - Proyección S2B GPU (`vllm==0.34.0`, `837.33 tok/s`, `max_new_tokens=4096`, L40S `$1.95/h`, sin overhead de arranque de contenedores `~146 s ≈ $0.08/worker`):
      - `all_curated` (`2,763` fármacos + `428` CRISPR = `5,954` perts): `n_repeats=5` → `29,770` gens, `29.70 h`, **`$57.92`**; `n_repeats=3` → `17,862` gens, `17.82 h`, **`$34.75`**.
      - `with_moa_only` (`2,548` + `428` = `5,524` perts): `n_repeats=5` → `27,620` gens, `27.55 h`, **`$53.73`**; `n_repeats=3` → `16,572` gens, `16.53 h`, **`$32.24`**.
      - `launched_only_plus_anchors` (`2,320` + `428` = `5,068` perts): `n_repeats=5` → `25,340` gens, `25.27 h`, **`$49.28`**; `n_repeats=3` → `15,204` gens, `15.16 h`, **`$29.57`** (margen estrecho de `$0.43` antes de overhead de carga Modal).
- **Riesgos / pendientes para la siguiente sesión (S2B):**
  - **Decisión de presupuesto S2B (`CERRADA` — máxima potencia sin recortes):** Aprobado lanzar S2B sobre la cohorte completa **`all_curated`** (`2,763` fármacos × 2 contextos + `428` genes CRISPRi = `5,954` perturbaciones) con **`n_repeats=5`** (`29,770` generaciones, proyección conservadora `~$57.92` brutos / `~$28` netos tras los `$30` de Modal Starter). No recortar catálogo ni bajar a `n_repeats=3` para encajar en el límite gratuito; en S2B optimizar el tamaño de batch continuo en `vllm==0.34.0` (`> 32` en L40S de 48 GB) para reducir GPU-horas manteniendo fidelidad matemática 1:1.
  - **Trampa real descubierta (Broad Hub CXSMILES RFC-4180):** `repurposing_samples_20200324.txt` envuelve 2,926 CXSMILES (`|c:...|`) en comillas dobles RFC-4180 y contiene 2 `\x0b` (vertical tabs) en `vendor_name`; `parse_broad_tsv` lee por línea física y desempaqueta comillas externas balanceadas.
  - **Nota menor v0.2 (desempate InChIKey):** 2 sales (`ibuprofen-lysine`, `dimenhydrinate`) ganaron a sus bases libres por mayor `n_qc0_samples`, y una colisión SMILES upstream fusionó `procyclidine` bajo `primaquine` (auditado en `skipped_entries.jsonl` y `merged_synonyms`; 0 impacto en controles positivos).
- **Siguiente sesión:** **S2B — `scripts/build_index_modal.py` + `scripts/build_null_distributions.py`** (batch distribuido en Modal GPU, matriz nula real `drug × drug` y empaquetado de índices `tahoe_solid` + `k562_aligned`).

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
