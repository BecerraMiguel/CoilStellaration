# BITÁCORA — Proyecto CoilStellaration (`coilgen`)

Diario de trabajo del proyecto. Registra **qué se hizo, qué se decidió (y por qué), qué se discutió,
qué ideas surgieron y qué queda abierto**, en orden cronológico y vinculado a commits.
Lo usamos Miguel y Claude en cada sesión. Complementa a `docs/ROADMAP.md`: el roadmap es el plan
(fuente de verdad de lo que queremos hacer); la bitácora es la historia (fuente de verdad de lo que
ocurrió y de las razones).

## Cómo usar este documento

- **Orden:** cronológico, **las entradas nuevas van al final** (se lee de arriba abajo como una historia).
  Para ver lo último, ir al final del archivo.
- **Una entrada por sesión de trabajo** o por grupo de commits con sentido propio. Las entradas sin
  commits (investigación, discusión) también valen.
- **Cada entrada lista los hashes de los commits que cubre** (7 caracteres). Frase tipo: "después del
  commit `abc1234` se hizo tal cosa".
- **Convención de auto-referencia:** el commit que añade o modifica una entrada de la bitácora no
  puede contener su propio hash. Por eso el hash de ese commit se cita en la **entrada siguiente**
  (campo "Commits", marcado como "(commit de la bitácora de la entrada N)").
- **Decisiones con ID** `D-NNN` (correlativo, nunca se reutiliza). ROADMAP y CLAUDE.md pueden
  referenciarlas por ID. Si una decisión se revoca, se añade una nueva decisión que la sustituye y se
  anota "sustituye a D-NNN"; no se edita la original.
- **Al empezar una sesión:** leer las últimas entradas y sus "Próximos pasos" y "Preguntas abiertas".
- **Al terminar una sesión (o tras un grupo de commits):** añadir la entrada, con hashes reales
  (`git log --oneline`).
- Idioma: español. Código, commits y README en inglés (ver D-001).

### Plantilla de entrada

```markdown
## Entrada N — AAAA-MM-DD — <título corto>

**Fecha:** AAAA-MM-DD
**Sesión / Fase:** <nº de sesión, fase del roadmap>
**Commits:** `hash` mensaje; `hash` mensaje (o "ninguno")

### Qué se hizo
- ...

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-NNN | ... | ... | ... |

### Discusiones y hallazgos
- ...

### Ideas (backlog)
- ...

### Preguntas abiertas
- [ ] ...

### Próximos pasos
- [ ] ...

### Modelo(s) de Claude usados
- ...
```

---

## Entrada 0 — 2026-11-11 — Descubrimiento

**Fecha:** 2026-11-11 (la sesión de investigación se prolonga hasta el 2026-11-12)
**Sesión / Fase:** Previa al proyecto (descubrimiento)
**Commits:** ninguno (el repositorio aún no existía)

### Qué se hizo
- Miguel encontró el post de LinkedIn sobre CoilStellaration (Proxima Fusion).
- Leímos la nota de prensa de Proxima, el paper completo (arXiv:2611.12689), la dataset card de
  Hugging Face y el repositorio de GitHub (`proximafusion/coilstellaration`).
- Se produjo una explicación detallada del problema, el dataset, el benchmark, el scoring y los
  baselines (resumida en `CLAUDE.md`).
- Se analizó el leaderboard en vivo (2026-11-11/12) para entender dónde está el margen real.

### Hallazgos clave del análisis del leaderboard
- **El baseline de círculos supera a los baselines de Proxima en factibilidad estricta.**
  `phanerozoic/coilstellaration-circle-baseline` (círculos planos de radio 0.3·R0, sin aprendizaje)
  logra 6.6 % de factibilidad estricta en `fixed_shape`, frente a ~5.1 % del mejor baseline de
  Proxima (media 0.117 vs ~0.177). Hay instancias triviales en el estrato `loose` y el ranking
  strict-first las premia.
- **Optimizador dentro del grafo + retrieval.** `phanerozoic/coilstellaration-coil-optimizer`:
  recuperación de coilsets de entrenamiento + semilla del ensemble de Proxima + Levenberg–Marquardt
  con operaciones `Loop` de ONNX (~150 pasos, jacobianos analíticos), ~2–3 s por instancia en una CPU.
  Resultado: media 0.961, factibilidad estricta 78.8 % (tight 65 %).
- **Ambigüedad de reglas:** "single forward pass" solo se hace cumplir mediante el contrato ONNX, así
  que hoy un optimizador en el grafo es válido. Probablemente se aclararán las reglas.
- **Criterio de ranking distinto:** el leaderboard ordena por factibilidad estricta y luego por media;
  el paper ordena por media.
- **Discrepancia HF vs paper:** el rango de d_CC/a es 0.1–0.7 en la dataset card y 0.3–0.7 en el paper.

### Motivación de Miguel
Entrar en la industria de fusión + IA, idealmente en Proxima Fusion. El proyecto debe ser a la vez
un trabajo técnico serio, un portfolio público y una vía de aprendizaje.

### Preguntas abiertas
- [ ] Ver las preguntas consolidadas en la Entrada 1.

### Próximos pasos
- Inicializar el repositorio y elaborar un plan (Entrada 1).

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 1 — 2026-11-12 — Fase 0: Inicialización del repositorio

**Fecha:** 2026-11-12
**Sesión / Fase:** Sesión 1, Fase 0 (Setup y fundamentos)
**Commits:**

| Hash | Mensaje |
|---|---|
| `dc0a2f4` | chore: initialize repository structure and tooling |
| `9cf503a` | chore: add upstream coilstellaration as submodule |
| `b4cbdf2` | docs: add CLAUDE.md with project and challenge context |
| `b12d6ed` | docs: describe compute resources (Colab, university GPUs) in CLAUDE.md |
| `b397ce7` | chore: lock environment |
| `9c34499` | test: skip upstream import when CPU lacks AVX; document local JAX blocker |
| `5bfa3f1` | docs: add project roadmap (v1.2) |
| (este) | docs: add project journal (bitácora) with entries 0–1 — su hash se cita en la Entrada 2 |
| (condicional) | docs: reference bitácora workflow in CLAUDE.md — su hash se cita en la Entrada 2 |

### Qué se hizo
- Estructura del repo y herramientas (`dc0a2f4`): `.gitignore`, pre-commit, `.python-version`,
  LICENSE (MIT), README, `pyproject.toml`, paquete `src/coilgen/`, test de humo y carpetas
  `configs/`, `notebooks/`, `scripts/`, `data/`, `docs/papers/`.
- Upstream añadido como submódulo en `external/coilstellaration`, fijado en `5b925cf` (`9cf503a`).
- `CLAUDE.md` con todo el contexto del proyecto y del reto (`b4cbdf2`), luego ampliado con la
  estrategia de cómputo (`b12d6ed`).
- Entorno bloqueado con `uv.lock` (`b397ce7`).
- Después de `b397ce7` se detectó que JAX no funciona en la CPU local (D-008) y en `9c34499` se
  adaptó el test de humo y se documentó el bloqueo.
- Descarga del subconjunto `results` del dataset (0.309 GB; train 253,250 / eval 13,299; 178
  columnas) a la caché de HF, fuera de git.
- Después de `9c34499` se redactó el roadmap (v1.2) y se commiteó como `5bfa3f1`.
- Esta bitácora.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-001 | **Idiomas:** código, comentarios, commits, README y CLAUDE.md en inglés; ROADMAP y BITACORA en español. | Repo público, audiencia profesional (Proxima, comunidad); los documentos de trabajo en español facilitan el aprendizaje de Miguel. | Todo en inglés (peor para aprender y reflexionar); todo en español (menos alcance y profesionalidad en el código). |
| D-002 | **Upstream como submódulo git** en `external/coilstellaration`, fijado en `5b925cf` (upstream main, 2026-11-12), instalado como dependencia editable por ruta vía `[tool.uv.sources]`. | Reproducibilidad exacta, código legible e inspeccionable, bump del pin deliberado y registrado. | Dependencia git de pip (menos legible/inspeccionable); copia en el repo (carga de licencia y mantenimiento); fork (divergencia innecesaria). |
| D-003 | **Paquete propio `coilgen`** con layout `src/`; backend de build `hatchling`; versión fija 0.1.0. | Layout `src/` evita importar por accidente el árbol de trabajo; hatchling es simple y es el que usa upstream. | Layout plano; setuptools/poetry. |
| D-004 | **uv + Python 3.12**; `uv.lock` commiteado; dependencias de desarrollo en `[dependency-groups]`. | Upstream exige >=3.12 y fija `desc-opt==0.17.1`; uv da entornos reproducibles y rápidos. | pip/conda/poetry. |
| D-005 | **Los datos nunca se commitean.** Caché de HF; solo se descargó el subconjunto `results` (0.309 GB); `coilsets` (2.3 GB) se difiere; `metrics` (213 GB) jamás completo. El PDF del paper va en `docs/papers/` ignorado por git. | Tamaño, buenas prácticas y licencia arXiv (no redistribuir). | Git LFS / DVC (innecesario: el dataset es público en HF); descargar todo (inviable en local). |
| D-006 | **Tooling:** ruff (línea 100; reglas E,F,I,UP,B,PTH,NPY), configuración de pre-commit (aún no instalada como hook), pytest; licencia MIT; Conventional Commits; todo commit se registra aquí. | Calidad y trazabilidad desde el inicio, con coste mínimo. | black+flake8+isort por separado; commits libres. |
| D-007 | **Cómputo en tres niveles** (aporte de Miguel): local = desarrollo, tests y EDA ligero; Colab = prototipos; GPUs del grupo de investigación de la universidad = recurso principal; cloud de pago = respaldo. | La máquina local (2 núcleos, 3 GB, sin GPU) no es el límite del proyecto; hay acceso a GPUs. | Planificar todo para la máquina local; depender de cloud de pago. |
| D-008 | **HALLAZGO:** la CPU local (Intel Celeron N2840) no tiene AVX. `jaxlib 0.9.2` se niega a importarse (`RuntimeError`) y da `SIGILL` si se salta la comprobación; compilar jaxlib desde fuente es irreal con 3 GB de RAM. **Consecuencia:** todo lo que use JAX/DESC/`coilstellaration` corre en Colab o en el cluster; `tests/test_smoke.py` omite el import de upstream si no hay AVX. ROADMAP actualizado a v1.2. | Es una limitación de hardware, no un fallo de configuración. | Compilar jaxlib desde fuente; forzar el import; cambiar de framework (perdería coherencia con upstream y DESC). |
| D-009 | **Roadmap elaborado con Claude Fable** (tarea de planificación profunda). Estructura: 10 fases (0 setup y fundamentos; 1 EDA y anatomía del score; 2 reproducción de baselines + harness de evaluación + primer envío de plomería; 3 revisión de literatura en paralelo; 4 métricas diferenciables en JAX; 5 Track A v1 physics-informed de un solo pase; 6 Track A v2 avanzado/multimodal; 7 Track B retrieval + refinamiento; 8 evaluación final y ablations; 9 write-up y difusión). Apuestas A1–A8 (métricas JAX diferenciables; entrenamiento physics-informed contra el score; canonicalización; hindsight relabeling; modelos multimodales; parametrizaciones con sesgo físico; retrieval; refinamiento amortizado/unrolled). **Track A** = single pass puro (sin evaluación física ni datos de entrenamiento embebidos en el grafo de inferencia); **Track B** = híbrido, etiquetado con su coste de inferencia. Hitos M0 2026-11-23 → M9 2027-06-20, con puntos go/no-go G1–G6. Política de modelos: Fable para investigación profunda, diseño novedoso, numérica sutil y revisión crítica; Opus para algoritmos centrales, arquitectura, revisión de código y análisis; Sonnet para código rutinario, EDA, tests, informes y bitácora; Haiku para tareas masivas/mecánicas; escalar tras 2 fallos. | Un plan por fases con criterios de salida y puntos de decisión reduce el riesgo; separar A y B mantiene la honestidad del resultado ante la ambigüedad de reglas (hilo conductor: frontera de Pareto calidad vs. cómputo de inferencia). | Plan informal sin hitos; centrarse solo en retrieval + refinamiento (el enfoque que ya domina el leaderboard, menos original y dependiente de la aclaración de reglas). |
| D-010 | **Modelos por subagente en esta sesión:** setup → Sonnet; roadmap → Fable; bitácora → Sonnet; sesión principal Opus 5.5. | Ajustar coste y capacidad a la tarea (ver política en D-009 y ROADMAP §5). | Usar un único modelo para todo. |

### Discusiones y hallazgos
- Durante el setup se reescribió una vez el historial local de git para separar el commit del
  submódulo del commit de estructura (antes de cualquier otra cosa y sin remoto, así que no hay
  consecuencias). Desde ahora el historial no se reescribe.
- Las revisiones de los hooks de pre-commit no se verificaron contra las últimas versiones.
- La configuración de pytest de upstream no aplica desde la raíz de nuestro repo: hay que pasar
  rutas explícitas (`uv run pytest external/coilstellaration/src/.../scoring_test.py`).
- REGCOIL (binario Fortran) no está compilado: solo se necesita para generar datos.
- El roadmap anota que los detalles de `metrics_utils_v2`, la exportación ONNX y las mallas de
  evaluación se tomaron de resúmenes y están por verificar en las fases 0–2.

### Ideas (backlog)
- A1 `coilgen.physics`: métricas del benchmark en JAX, rápidas y diferenciables (habilita todo lo demás).
- A4 Hindsight relabeling: cualquier coilset con métricas `g(c)` es un par válido `(b, r=g(c)) → c`.
- A5 Oráculo best-of-K como test barato para decidir si merece la pena invertir en modelos multimodales.
- A8 Refinamiento amortizado/unrolled (K pasos de Gauss–Newton/LM con hiperparámetros aprendidos).
- Write-up: contribución como frontera de Pareto calidad vs. cómputo de inferencia, con el baseline
  de círculos siempre como referencia.
- Escalera trivial de baselines (círculos, vecino más próximo) antes de entrenar nada.

### Preguntas abiertas
Para Miguel:
- [ ] ¿Crear el repo en GitHub: público desde ya o a partir de M2? ¿Nombre de usuario de GitHub/HF?
- [ ] Detalles del cluster: ¿SLURM o SSH? GPUs y cuotas, internet en nodos, contenedores, permiso del grupo.
- [ ] Horas semanales reales y fechas límite externas.
- [ ] Presupuesto para Claude (y cloud de pago como contingencia).
- [ ] Nivel de partida en JAX, ML generativo y electromagnetismo.
- [ ] Prioridad: Track A (más original) o Track B (scores más altos); propuesta por defecto: A primero.

Para los organizadores:
- [ ] Alcance de "single forward pass" (iteración en el grafo, datos embebidos, física en inferencia).
- [ ] Límites de tiempo y memoria por instancia; opset de ONNX soportado.
- [ ] ¿Se pueden usar las entradas sin etiquetas del split de evaluación durante el entrenamiento?

### Próximos pasos (Fase 0)
- [ ] Notebook de Colab que verifique JAX/DESC/coilstellaration y calcule las métricas de una fila.
- [ ] Documento de acceso al cluster: `docs/COMPUTE.md`.
- [ ] Remoto en GitHub + CI.
- [ ] Lecturas de fundamentos (ver ROADMAP, Fase 0).
- [ ] Publicar la pregunta de reglas a los organizadores (M0, 2026-11-23).

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal y revisión).
- Sonnet 5.5 (subagente de setup del repo y de esta bitácora).
- Fable 5.2 (subagente del roadmap).

---

## Entrada 2 — 2026-11-26 — Repositorio publicado en GitHub

**Fecha:** 2026-11-26
**Sesión / Fase:** sesión 2, Fase 0
**Commits:** `af950ce` docs: add project journal (bitácora) with entries 0–1 (commit de la bitácora
de la Entrada 1); `b8591ea` docs: reference bitácora workflow in CLAUDE.md (citado en la Entrada 1
como "condicional"); más el commit que añade esta entrada (su hash se cita en la Entrada 3).

### Qué se hizo
- Miguel creó el repositorio público `BecerraMiguel/CoilStellaration` en GitHub.
- Después de `b8591ea` se añadió el remoto `origin` por SSH
  (`git@github.com:BecerraMiguel/CoilStellaration.git`, clave `~/.ssh/id_ed25519_github` ya
  configurada) y se hizo `git push -u origin main` con los 9 commits de la Entrada 1.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-011 | **Repo público en GitHub desde el inicio**, remoto por SSH, rama única `main` por ahora. | El historial y la bitácora muestran el proceso, no solo el resultado (valor de portafolio); facilita CI y llevar el código al cluster/Colab con `git clone --recurse-submodules`. Datos, PDFs y checkpoints ya están en `.gitignore`. | Privado hasta M2 (se pierde la trazabilidad pública del proceso); HTTPS con token (SSH ya estaba configurado). |

### Discusiones y hallazgos
- El email de los commits (identidad global de git) queda visible en el historial público; Miguel
  lo aceptó al crear el repo. Si se quiere ocultar en el futuro: email `noreply` de GitHub para los
  commits nuevos (el historial ya publicado no se reescribe).
- El hito M0 (2026-11-23) ya pasó: la pregunta de reglas a los organizadores sigue pendiente.

### Próximos pasos (Fase 0)
- [ ] CI con GitHub Actions (ruff + pytest; en los runners de GitHub sí hay AVX, así que también
  corre el import de upstream).
- [ ] Notebook de Colab que verifique JAX/DESC/coilstellaration y calcule las métricas de una fila.
- [ ] `docs/COMPUTE.md` con el acceso al cluster.
- [ ] Publicar la pregunta de reglas a los organizadores.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal; tarea corta, sin subagente).

---

## Entrada 3 — 2026-11-26 — Autoría de los commits

**Fecha:** 2026-11-26
**Sesión / Fase:** sesión 2, Fase 0
**Commits:** `4a151ec` docs(bitacora): add entry 2 (GitHub remote) (commit de la bitácora de la
Entrada 2); más el commit que añade esta entrada (su hash se cita en la Entrada 4).

### Qué se hizo
- Miguel vio a Claude como contribuidor en GitHub. En un primer momento se interpretó que no quería
  aparecer con Claude: se reescribió el historial para quitar el trailer `Co-Authored-By` y se hizo
  push forzado.
- Miguel aclaró que sí quiere a Claude como **coautor**, siempre que él sea el **autor**. Esa ya era
  la situación original (autor de todos los commits: Miguel Becerra; Claude solo en el trailer), así
  que se restauró el historial original desde el tag local `backup/pre-rewrite` y se volvió a hacer
  push forzado. Los hashes vuelven a ser los originales; las Entradas 1–2 siguen siendo válidas.
  La versión sin trailer queda solo como tag local `backup/no-trailer` (no publicado).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-012 | **Autoría:** Miguel es siempre el autor de los commits; Claude figura solo como coautor mediante el trailer `Co-Authored-By: <modelo> <noreply@anthropic.com>`. Además, cada entrada de la bitácora registra qué modelo hizo qué. | Proyecto de portafolio de Miguel, con transparencia sobre el uso de IA. | Quitar el trailer (se probó y se revirtió: Miguel prefiere la coautoría visible). |

### Discusiones y hallazgos
- GitHub muestra a los coautores en la lista de contribuidores junto al autor; no se controla el
  orden. La autoría real de cada commit (campo *author*) es de Miguel en todos los casos.
- Desde ahora el historial publicado no se vuelve a reescribir.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal; tarea corta, sin subagente).

---

## Entrada 4 — 2026-11-26 — Segundo PC de trabajo (Ryzen, con AVX)

**Fecha:** 2026-11-26
**Sesión / Fase:** sesión 3, Fase 0
**Commits:** `bc9b0dd` docs: clarify commit authorship convention; add journal entry 3 (commit de la
bitácora de la Entrada 3); más el commit que añade esta entrada y actualiza `CLAUDE.md` (su hash se
cita en la Entrada 5).

### Qué se hizo
- Se preparó un segundo PC de trabajo (AMD Ryzen 5 3500U, 4 núcleos / 8 hilos, 5.7 GB RAM, sin GPU,
  Ubuntu 26.04) clonando el repo desde GitHub e inicializando el submódulo (sigue en `5b925cf`).
- Instalación de uv (`~/.local/bin`) y `uv sync`. `booz-xform` (dependencia de `constellaration`)
  no tiene wheel y se compila desde fuente: hizo falta instalar por apt `build-essential cmake
  ninja-build libnetcdf-dev`, y limpiar su caché (`uv cache clean booz-xform`) porque un intento
  fallido dejó un `CMakeCache` apuntando a un `ninja` temporal inexistente.
- **Esta CPU sí tiene AVX/AVX2:** JAX 0.9.2 (CPU), DESC 0.17.1 e `import coilstellaration` funcionan.
  Pasan nuestros tests (2) y `scoring_test.py` de upstream (41).
- Hook de pre-commit instalado (todos los checks pasan) y kernel de Jupyter "Python (coilgen)".
- Git: identidad `Miguel Becerra <miguelfer.becerra@gmail.com>` a nivel de repo (no global), clave
  SSH propia de este PC registrada en GitHub, remoto `origin` cambiado de HTTPS a SSH,
  `pull.rebase=true`.
- Primer `git pull` desde este PC: trajo `bc9b0dd` (hecho en el PC Celeron) por fast-forward.
- `CLAUDE.md`, sección *Compute resources*: ahora describe ambos PCs, cómo distinguirlos y el flujo
  de sincronización.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-013 | **Dos PCs locales sincronizados solo vía GitHub.** Cada sesión empieza con `git pull` y termina con commit + `git push`; el trabajo a medias se commitea (`wip:` o rama) antes de cambiar de PC. `pull.rebase=true`. Cada PC tiene su propia clave SSH. Lo no versionado (`.venv`, datos, caché de HF, outputs, memoria de Claude) es local de cada PC; el contexto compartido va en CLAUDE.md, ROADMAP y BITACORA. **Matiza D-008:** el bloqueo de JAX aplica solo al PC Celeron; el PC Ryzen sirve para desarrollo y pruebas pequeñas con JAX/DESC (el entrenamiento real sigue en Colab/cluster). | El PC Ryzen permite iterar en local con JAX/DESC sin depender de Colab; git ya es la fuente de verdad del proyecto. | Sincronizar carpetas (Dropbox/rsync: rompe `.git` y `.venv`); trabajar solo en el Ryzen (Miguel quiere usar ambos). |

### Discusiones y hallazgos
- Reparto sugerido: Celeron para documentación, bitácora, lectura, escritura de código y EDA con
  pandas/pyarrow; Ryzen para todo lo que ejecute JAX/DESC. El código JAX escrito en el Celeron se
  prueba en el Ryzen tras un pull.
- El conflicto más probable entre PCs es `docs/BITACORA.md` (se toca en cada commit): hacer pull
  antes de editarla.

### Próximos pasos (Fase 0)
- [ ] Activar `git config pull.rebase true` también en el PC Celeron.
- [ ] Siguen pendientes los de la Entrada 2 (CI, notebook de Colab, `docs/COMPUTE.md`, pregunta de
  reglas a los organizadores). El notebook de verificación de JAX/DESC puede prototiparse ya en el
  PC Ryzen.

### Modelo(s) de Claude usados
- Sonnet 5.5 (sesión principal en el PC Ryzen; sin subagentes).

---

## Entrada 5 — 2026-11-26 — Fase 0: verificación del pipeline, CI y roadmap v1.3

**Fecha:** 2026-11-26
**Sesión / Fase:** sesión 3, Fase 0
**Commits:** `6d9df58` docs: describe both local PCs and sync workflow; add journal entry 4 (commit
de la bitácora de la Entrada 4); `c0bb355` feat(scripts): add environment check and in-process
quick-check scoring; `39f5ce3` ci: add GitHub Actions workflow with lint and test jobs; más el commit
que añade esta entrada, ROADMAP v1.3 y cambios de `CLAUDE.md` (su hash se cita en la Entrada 6).

### Qué se hizo
- **Revisión completa del repo** con Miguel (qué es el reto, dataset, scoring, plan) y aclaraciones:
  estructura del dataset, "un solo forward pass", tracks del benchmark vs. tracks del proyecto.
- **Dataset `results` descargado en el PC Ryzen** (revisión fijada por upstream `f505cc8`). Recuentos
  verificados: 266,549 muestras = pares (frontera, requisitos) sobre 14,496 fronteras; **todas**
  tienen coilset REGCOIL; 177,341 (66.5 %) tienen además coilset DESC (~12.3 por frontera);
  138,711 coilsets DESC cumplen `meets_relative_error_thresholds`. Retención DESC por N_FP:
  2 → 99 %, 3 → 86 %, 4 → 52 %, 5 → 36 %. Track fijo 53,206 / 2,771 (coincide con el paper).
- **`scripts/check_env.py`**: evalúa con DESC (mismo código que el leaderboard) el coilset de
  referencia de filas del split eval y comprueba que reproduce sus objetivos. Resultado en 2 filas
  tight de `fixed_shape`: error relativo ≤ 8e−15 en las 4 métricas, S = 1, strict. **El entorno y el
  pipeline de evaluación son exactos.** Coste en el PC Ryzen: primera instancia ~23 s (reconstruir
  equilibrio) + ~76 s (métricas, incluye compilación JIT); siguientes en el mismo proceso ~3 s + ~6 s;
  pico de memoria ~3.7 GB.
- **`examples/run_benchmark_scoring.py` de upstream está roto**: el subproceso de cada instancia
  hace `from coilstellaration.examples import ...`, módulo que no existe en el paquete instalado,
  así que todas las instancias fallan y puntúan 0 en silencio (el resumen muestra 0.0 sin error).
  Sigue igual en el `main` de upstream a 2026-11-26.
- **`scripts/quickcheck_score.py`**: sustituto propio, en un solo proceso, que sigue los 6 pasos del
  README de upstream (cargar filas, predecir, métricas DESC, score). Primera instancia tight con el
  checkpoint MLP incluido: **S = 5.8e−3**, violaciones d_CC 0, d_CP 0, κ 0, **ε 5.15**: el modo de
  fallo dominante descrito en el paper. Las instancias siguientes no se pudieron evaluar por memoria
  (ver hallazgos).
- **CI en GitHub Actions** (`.github/workflows/ci.yml`): job `lint` (pre-commit con `uvx`, sin
  construir el entorno) y job `tests` (submódulo, dependencias de sistema, `uv sync --locked`,
  nuestros tests y `scoring_test.py` de upstream). Acciones fijadas por hash como en upstream.
- **ROADMAP v1.3**: PC Ryzen en §6.1 y Fase 0; casillas de la Fase 0 marcadas con sus commits;
  primera medida del coste de DESC en la Fase 2; calendario recalibrado; supuesto 2 parcialmente
  verificado; respuestas a preguntas ya resueltas (repo público, usuario de GitHub).
- `CLAUDE.md`: comandos nuevos, aviso del bug de upstream, cambio de ranking del leaderboard, límite
  de memoria del PC Ryzen.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-014 | **Scoring local con script propio en un solo proceso** (`scripts/quickcheck_score.py`) en lugar de `run_benchmark_scoring.py` de upstream; no se parchea el submódulo. Es el germen del harness de la Fase 2. | El script de upstream no evalúa nada en el pin actual; además, un solo proceso reutiliza la compilación JIT (~10 s/instancia en vez de ~100 s). | Parchear upstream en el submódulo (prohibido por D-002); subir el pin (el bug sigue en `main`). |
| D-015 | **Calendario recalibrado +2 semanas** (M0 → 2026-12-06, M9 → 2027-07-04), conservando las fechas originales entre paréntesis. | M0 venció el 2026-11-23 con tareas abiertas; mejor un plan realista que uno ignorado. | Mantener fechas (dejarían de servir para decidir); replanificar a fondo sin conocer aún las horas semanales reales. |
| D-016 | **CI con dos jobs** (lint rápido + tests con entorno completo) en cada push a `main` y en cada PR; versiones de acciones fijadas por hash. | Detecta en minutos errores de formato, de dependencias o de tests en una máquina limpia, independiente de los dos PCs; los runners de GitHub tienen AVX, así que también prueban upstream. | Solo lint (no detectaría entornos rotos); ejecutar DESC pesado en CI (lento y caro para cada push). |

### Discusiones y hallazgos
- **Cambio de ranking del leaderboard** (upstream `c60811b`, 2026-11-16; `36212bb`, 2026-11-13): la
  portada ordena ahora por **frente de Pareto de score (strict o media) vs. coste (tiempo medio de
  inferencia por instancia o nº de parámetros)**; la tabla solo por score pasa a una pestaña aparte.
  Encaja con el hilo conductor del ROADMAP (frontera calidad vs. cómputo) y quita ventaja automática
  a los optimizadores lentos dentro del grafo. Nuestro pin (`5b925cf`) aún no incluye ese código;
  subir el pin es una decisión pendiente (solo afecta a `leaderboard/`).
- **Memoria del PC Ryzen**: con el escritorio abierto quedan ~3.6 GB libres y el swap es de 512 MB;
  la evaluación DESC (~3.7–3.9 GB) provoca que el sistema mate el proceso (OOM) **sin mensaje de
  error en la salida**: la salida simplemente se corta (comprobar con `journalctl -k | grep -i oom`).
  Ocurrió 3 veces. Solución propuesta: ampliar el swapfile a 8 GB.
- Pendientes para el EDA: 102,641 filas sin estrato (89,208 sin coilset DESC + 13,433 con DESC);
  el track variable da 168,576 / 8,765 filas por la columna `benchmark/variable_shape_track` frente a
  155,850 / 8,058 del paper (probablemente por el filtro `meets_relative_error_thresholds`).
- Posible contribución a upstream: abrir un issue sobre el bug de `run_benchmark_scoring.py`
  ("aportar antes de pedir", ROADMAP §8.3). Pendiente de que Miguel decida.

### Próximos pasos (Fase 0, M0 → 2026-12-06)
- [ ] Ampliar el swap del PC Ryzen y repetir `quickcheck_score.py --n 4` para tener el score de las
  4 instancias y el coste en caliente.
- [ ] Comprobar que la CI pasa en GitHub.
- [ ] Cuenta y token de Hugging Face; cuenta de W&B.
- [ ] Lectura del paper con notas propias (`docs/notes/00_paper_dudas.md`).
- [ ] `docs/COMPUTE.md` (acceso al cluster) y notebook de arranque en Colab.
- [ ] Publicar la pregunta de reglas (revisarla a la luz del ranking por Pareto) y, si Miguel quiere,
  el issue del bug.
- [ ] Captura del leaderboard en `docs/reports/leaderboard_snapshots/`.

### Modelo(s) de Claude usados
- Sonnet 5.5 (sesión principal en el PC Ryzen; sin subagentes).

---

## Entrada 6 — 2026-11-26 — Scoring del baseline, captura del leaderboard y estado de la Fase 0

**Fecha:** 2026-11-26
**Sesión / Fase:** sesión 3, Fase 0
**Commits:** `8192bfb` docs: roadmap v1.3, recalibrated calendar, journal entry 5 (commit de la bitácora
de la Entrada 5); `8c0478e` feat(scripts): add reproducible leaderboard snapshot script; más el commit
que añade esta entrada, la captura del leaderboard y los cambios de ROADMAP y `CLAUDE.md` (su hash se
cita en la Entrada 7).

### Qué se hizo
- **CI verde a la primera** en `8192bfb` (lint ~17 s, tests ~1 min 20 s en máquina limpia de GitHub).
- **Swap del PC Ryzen ampliado a 8 GB** (Miguel). `quickcheck_score.py --n 4` ya corre sin OOM.
- **Scoring del checkpoint MLP incluido** (fixed_shape, tight, 4 instancias, local, no oficial):

  | # | S | v(d_CC) | v(d_CP) | v(κ) | v(ε) | tiempo |
  |---|---|---|---|---|---|---|
  | 0 | 5.8e−3 | 0 | 0 | 0 | 5.15 | 108 s (incluye JIT) |
  | 1 | 2.0e−2 | 0.090 | 0.040 | 0.289 | 2.86 | 9.9 s |
  | 2 | 8.9e−7 | 0.471 | 0.075 | 1.16 | 9.67 | 9.3 s |
  | 3 | 3.2e−6 | 0.151 | 0.006 | 0 | 12.3 | 9.3 s |

  Media 0.0065, strict 0 %. Total 145 s, pico 3.5 GB. Coherente con el paper: el error de campo
  (violaciones 3–12) destruye el score aunque la geometría sea casi correcta. 4 instancias no son
  estadística, solo comprueban el pipeline de punta a punta.
- **Captura del leaderboard** `docs/reports/leaderboard_snapshots/2026-11-26.md`, generada con
  `scripts/leaderboard_snapshot.py` desde el dataset público de resultados del Space (revisión
  `854fbcf`, 63 envíos): ranking por score y primer frente de Pareto (strict vs. tiempo) por track.
- ROADMAP: paper leído, cuentas de HF y W&B creadas (los tokens se configuran al usarlos),
  captura del leaderboard hecha, notebook de Colab pospuesto (D-017), ejercicio de Biot–Savart
  pospuesto por decisión de Miguel.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-017 | **Notebook de Colab y `check_env.py` en GPU pospuestos a la Fase 2.** | En la Fase 0 solo repetiría S = 1, ya demostrado en el PC Ryzen; su valor real (coste de DESC en GPU, Colab listo para entrenar) aparece en la Fase 2. Propuesta de Miguel. | Hacerlo ahora por completar la lista. |

### Discusiones y hallazgos
- **El leaderboard avanzó muchísimo en dos semanas** (12 → 26 de noviembre):
  - fixed_shape: el mejor pasa de 78.8 % a **100 % strict** (`wolfoftizirane/...-resmlp-lm-repair-fixed`,
    red pequeña + LM en el grafo, ~1.6 s/instancia). Varios envíos superan el 95 %.
  - variable_shape: mejor 94.7 % strict (`wolfoftizirane/...-screened-projection`, ~0.46 s).
  - **Modelos rápidos** (~0–1 ms, probablemente sin optimizador en el grafo): `phanerozoic/...-direct`
    con 44–49 % strict y media 0.68–0.74 en fixed; `petro-popov/...-direct-phys-resmlp` (nombre
    sugerente de entrenamiento con física, nuestra apuesta A2) con 22 % / 0.38.
  - **Consecuencia:** los objetivos L3 del ROADMAP (S̄ ≥ 0.30, strict ≥ 10 %) y en parte L4 ya los
    superan terceros. Es un punto de decisión G6 adelantado: hay que revisar la estrategia (qué
    aporte original queda: ¿frontera de Pareto?, ¿estrato tight en un solo paso?, ¿variable_shape?,
    ¿coste por instancia?) antes de entrar de lleno en las fases 1–2.
- Los resultados no indican si un envío es puro o híbrido; los baselines de Proxima no están en el
  dataset de resultados.

### Próximos pasos
- [ ] **Sesión de revisión estratégica (G6 adelantado)** a la vista del leaderboard; actualizar los
  objetivos L3/L4 y, si cambia el enfoque, las fases 5–7 del ROADMAP.
- [ ] Pendientes de Miguel para cerrar M0 (2026-12-06): `docs/COMPUTE.md` (cluster) y pregunta de
  reglas a los organizadores; issue del bug de upstream (opcional).
- [ ] Después: Fase 1 (EDA).

### Modelo(s) de Claude usados
- Sonnet 5.5 (sesión principal en el PC Ryzen; sin subagentes).

---

## Entrada 7 — 2026-12-01 — Revisión estratégica (G6) y cierre de la Fase 0

**Fecha:** 2026-12-01
**Sesión / Fase:** sesión 4, cierre de la Fase 0 y paso a la Fase 1
**Commits:** `72f161f` docs: leaderboard snapshot 2026-11-26, phase 0 status, journal entry 6 (commit de la
bitácora de la Entrada 6); más el commit que añade esta entrada, ROADMAP v1.4, la captura del
2026-12-01 y los cambios de `CLAUDE.md` (su hash se cita en la Entrada 8).

### Qué se hizo
- **Estado del leaderboard al 2026-12-01** (71 envíos; captura `docs/reports/leaderboard_snapshots/2026-12-01.md`,
  revisión de resultados `2ef1e7b`). fixed_shape: máximo 1.000 strict; variable_shape: 0.996
  (`a-hernandez/coilstellaration-net-lm`, ~0.6 s/instancia).
- **Lectura de fichas públicas** de modelos clave para clasificar enfoques (solo 3 de ~20 leídas;
  no es exhaustivo):
  - `petro-popov/...-direct-phys-resmlp`: ResMLP puro (Loop = 0, ~1.8 ms), MSE de arranque (3,000 pasos) + pérdida
    física diferenciable (Biot–Savart + hinge de las 4 métricas con margen del 5 %), *boundary mixup*; ~7 min en una
    CPU de portátil. Strict 0.22, media 0.38 (tight ≈ 0).
  - `phanerozoic/coilstellaration-direct`: MLP residual puro (`model.onnx`, `variable.onnx`) y variantes con
    una red "correctora" que lee el error de campo y las distancias de la primera predicción
    (`corrected*.onnx`); entrenadas con un modelo diferenciable de las métricas y mezcla de fronteras. Strict
    ~0.44–0.49 (puro, ~1 ms) y 0.62–0.72 (con corrector, 60–270 ms). Que las variantes lentas sean las
    correctoras es una deducción por latencia, no confirmada.
  - `Oursdesvosges/...-phys-resnet-loopfree-fixed`: "Loop = 0" pero con 20 etapas de Lagrangiano aumentado
    desenrolladas dentro del grafo (física en el grafo): strict 0.90. Que un grafo no tenga bucles **no** lo hace
    un solo pase en nuestro sentido (Track B).
- **Hallazgo:** los resultados por instancia de todos los envíos (score, violaciones por métrica, coilset predicho)
  son públicos (71 ficheros parquet, 1.6 GB). Base única de análisis; **nunca** para entrenar (instancias del
  split de evaluación).
- **ROADMAP v1.4** (ver D-018): Track A como línea principal, objetivos relativos, bloque B del EDA con el
  estudio de los resultados públicos, receta pública pura reproducida en la Fase 2, Fase 7 (híbridos) como trabajo
  futuro, sin compromiso de horas semanales. `CLAUDE.md` actualizado.
- **MCP de Colab:** Miguel cree que está conectado, pero **no lo está**: `claude mcp list` solo muestra Claude Docs,
  Picsart, Notion (sin autenticar), Google Drive, Gmail y Google Calendar. Existe un MCP oficial de Google
  (anunciado el 2026-03-17): servidor local `uvx git+https://github.com/googlecolab/colab-mcp` que se conecta a un
  cuaderno abierto en el navegador, y un endpoint alojado `https://colaboratory.googleapis.com/mcp` (autenticación de
  Google Cloud) con herramientas `create_runtime`, `execute_code`, `list_runtime_specs`, etc. (`execute_code`
  se corta a los 600 s pero el código sigue ejecutándose). Los detalles de instalación y los límites del plan
  gratuito no están documentados en esas páginas; pendiente de verificar antes de instalar (ver Próximos pasos).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-018 | **Se ignora el ranking del leaderboard. Línea principal: Track A** (un solo forward pass, sin física en el grafo, con sustento físico), que responde a la pregunta del paper (¿puede una red sustituir la optimización?). Refinamiento, retrieval e híbridos pasan a **trabajo futuro**. El EDA (Fase 1) se amplía con el estudio de los 71+ resultados públicos (bloque B, solo análisis). L3 pasa a ser **relativo** a una línea base pública pura que reproducimos nosotros; L4 y la Fase 7 quedan como opcionales. | El leaderboard está saturado por híbridos (~100 % strict en 3 semanas); competir por ranking ya no aporta, mientras que la pregunta del paper sigue abierta (lo mejor conocido de un solo paso ronda ~0.45 strict y ~0.1 en tight). A un empleador de fusión + IA le aporta más criterio, análisis honesto y una pregunta bien elegida. Decisión de Miguel. | Perseguir la frontera de Pareto con refinamiento aprendido (opción B: terreno ocupado por híbridos); ir más allá del benchmark (opción D: se deja abierta como extensión futura). |

### Estado de la Fase 0 (cierre)
- **Cumplido:** entorno reproducible y CI verde, `check_env.py` (S = 1), scoring de baseline en local, captura del leaderboard,
  repo público, README/CLAUDE/BITACORA/ROADMAP, cuentas de GitHub/HF/W&B, paper leído.
- **Diferido por decisión de Miguel:** `docs/COMPUTE.md` (acceso al cluster, aún sin acceso; se usa Colab), pregunta de
  reglas a los organizadores, notebook de Colab (D-017), ejercicio de Biot–Savart.
- **Pendiente de la Definition of Done:** el "test de Feynman" (Miguel explica en 5 minutos, sin notas, qué entra y qué
  sale del modelo y cómo se puntúa); se registra en la bitácora cuando lo haga.

### Próximos pasos
- [ ] **Colab autónomo:** decidir y verificar la vía (servidor local con navegador vs. endpoint alojado), instalar con
  autorización de Miguel, definir permisos y reglas (sin secretos en Colab; solo datos públicos; tokens de HF/W&B en
  los secretos de Colab que configura Miguel).
- [ ] Fase 1 (EDA): bloque A (dataset) y bloque B (resultados públicos).
- [ ] Test de Feynman de la Fase 0 (Miguel).

### Modelo(s) de Claude usados
- Sonnet 5.5 (sesión principal en el PC Ryzen); un subagente de lectura web (`web-fetch`) para las páginas de Colab MCP.

---

## Entrada 8 — 2026-12-02 — Fase 1 completa: EDA del dataset (bloque A) y estudio de los resultados públicos (bloque B)

**Fecha:** 2026-12-02 → 2026-12-12 (interrumpida el 12-02 a las ~19:55; reanudada y cerrada el 12-12)
**Sesión / Fase:** sesión 5, Fase 1 (ejecutada completa por un subagente; Miguel la delegó)
**Commits:** `90d76cf` docs: roadmap v1.4 (strategy review D-018), snapshot 2026-12-01, journal entry 7
(commit de la bitácora de la Entrada 7); los commits de esta fase los hace la sesión principal y se
citan en la entrada siguiente.

### Qué se hizo
- **Código** (`src/coilgen/`): `coilgen.data` (revisiones fijadas en `configs/data.yaml`, lectura
  por columnas, cachés `.npy` memory-mapped de los 177,341 coilsets DESC y 266,549 REGCOIL,
  fronteras de ConStellaration, tracks/estratos exactos, split de validación propio) y
  `coilgen.analysis` (score vectorizado con paridad exacta con upstream, geometría de curvas de
  Fourier en NumPy testada contra DESC, resultados públicos del leaderboard, inspección de grafos
  ONNX, ejecutor reanudable de evaluaciones DESC, estilo de figuras).
- **Scripts reproducibles** (`scripts/fase1/`): `build_caches.py`, `eda_dataset.py` (bloque A sin
  DESC), `public_results.py` (bloque B), `desc_experiments.py` + `desc_summary.py` (experimentos con
  DESC en el split de validación: gauge, escalera trivial, sensibilidad, punto medio),
  `build_report_pdf.py`, y `run_desc_chunks.sh` (DESC por bloques en procesos nuevos, D-025).
- **Tests**: score (paridad con upstream), curvas (circunferencia, derivadas, gauge, Parseval,
  imágenes de simetría vs. DESC), splits y tracks sobre datos sintéticos, clasificación de envíos;
  tests con datos reales marcados `network` (recuentos del paper, split) y saltados por defecto.
- **Informes**: `docs/reports/01_eda.md` (bloque A), `docs/reports/01b_public_results.md`
  (bloque B, tabla de enfoques con procedencia), `docs/reports/01_fase1_informe.pdf` (+ fuente
  `.md`) para Miguel; figuras y cifras en `docs/reports/figures/fase1/`.
- **Datos descargados** (caché de HF, no versionados): `coilsets` (2.3 GB), `requirements`,
  `default` de ConStellaration (0.6 GB), resultados públicos completos con los ONNX (3.0 GB) en la
  revisión `2ef1e7b`, ~80 shards de equilibrios DESC. Nunca `metrics`.
- **Dependencias de desarrollo** añadidas con `uv add --dev`: `onnx<1.23` (inspección de grafos),
  `markdown`, `weasyprint` (PDF).
- ROADMAP v1.5 (casillas de la Fase 1 con su evidencia, fase activa, registro de cambios) y
  `CLAUDE.md` (layout, comandos, hechos del dataset corregidos).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-020 | **Scripts en `scripts/fase1/` en vez de los notebooks 01–06** del ROADMAP; la lógica en `src/coilgen/`; cada cifra va a un `numbers_*.json` versionado. | Reproducibles con un comando, pasan lint/CI, sin salidas que limpiar; la fase se delegó a un subagente y Miguel la revisa a través del informe. | Notebooks con jupytext (más interactivos, pero duplican lógica y salidas). |
| D-021 | **A3: no canonicalizar los objetivos** en el espacio de coeficientes; mantener la representación del dataset y evaluar κ/distancias del modelo en la rejilla de 200 puntos del evaluador. | El dataset ya es canónico en orden (99.0 %) y orientación (98.8 %); el origen de `t` no, pero desplazarlo cambia κ_max hasta 0.79 % (no es simetría del evaluador) y un prototipo de canonicalización aumentó la distancia entre soluciones (×1.12). | Canonicalizar origen/orden/orientación (sin ganancia y con riesgo de romper la factibilidad estricta). |
| D-022 | **Prioridad de apuestas para las Fases 5–6:** base A1+A2 (pérdida física diferenciable con margen, como los mejores puros) → **A5** (multimodalidad dentro del modelo: multi-hipótesis + selector o generativo destilado) → **A4** (hindsight relabeling + coilsets REGCOIL y los 13,433 DESC sin métricas) → **A6** (residuo sobre plantilla geométrica). Objetivo operativo: bajar la violación mediana de ε al fallar de ~0.6 a < 0.1. | Bloque B: los puros fallan casi solo ε, fallan en las mismas instancias (la unión de 12 puros ≈ el mejor) y nadie ha probado A5/A4/A6 en un modelo puro; bloque A: multimodalidad real. | Priorizar A3 (descartada en D-021); priorizar retrieval A7 (Track B por nuestra definición). |
| D-023 | **Split de validación propio v1**: 690 fronteras (5 % por celda N_FP × «tiene filas fixed», `sha256('coilgen-val-v1'+id)`), ids versionados en `configs/splits/val_boundaries_v1.txt`; todos los experimentos con DESC de la Fase 1 usan solo este split; el eval oficial = test. | Disjunto por frontera como el oficial; reproducible; estratificado por la variable que más cambia la retención (N_FP). | Estratificar por estrato (cambia por fila, no por frontera); muestrear al azar sin fichero (no reproducible si cambian datos o código). |
| D-024 | **Criterio de «puro» (Track A) para clasificar envíos**: grafo de profundidad fija sin evaluación de física y sin datos embebidos; un grafo sin `Loop` pero con pasos de optimización desenrollados o un corrector que evalúa el campo **no** es puro. Evidencia = ficha en el commit enviado + inspección del ONNX. | Las fichas son autodeclaraciones; el grafo es verificable (nodos, `Loop`, tablas `(53206, 225)`). | Fiarse solo del nombre o de la ficha («loop-free»). |
| D-025 | **Evaluación DESC en este PC siempre por bloques** de ≤ 25–50 evaluaciones en procesos nuevos (`desc_experiments.py --max-jobs`, `scripts/fase1/run_desc_chunks.sh`), con checkpoint JSONL, log con hora y memoria entre bloques, y sin otros análisis pesados en paralelo. | Un proceso largo acumula memoria (~35 MB/evaluación; ~4 GB tras 50) con solo ~1.8–3 GB libres; bloques de 50 llegaban a ~1.7–2.3 GB de swap, se bajó a 25. (La «parada» de ~9 h fue una suspensión del portátil, no el swap.) | Un solo proceso largo (incidente); limpiar cachés de JAX en caliente (frágil, no libera todo). |

### Discusiones y hallazgos
- **Recuentos del paper reproducidos exactamente** (fixed 53,206 / 2,771; variable 155,850 /
  8,058). Las discrepancias abiertas se deben a **13,433 coilsets DESC sin métricas DESC** (sin
  estrato): explican el track variable «de más» (168,576 / 8,765) y las celdas (3,7) y (5,8). La
  hipótesis del filtro `meets_relative_error_thresholds` era falsa. (3,8) no tiene coilsets DESC.
  El d_CC muestreado va de 0.10 a 0.70 (la ficha de HF tenía razón, el paper no).
- **Los objetivos son lo que alcanzó DESC, no los requisitos muestreados** (DESC cumple el
  requisito muestreado solo 35/55/14 % de las veces en d_CC/d_CP/κ). El estrato **loose está lleno
  de objetivos degenerados** (eval fixed loose: 48 % con ε ≥ 50 %, 38 % con d_CP < 0.05 a, 18 % con
  a·κ ≥ 10): por eso los círculos sin aprendizaje superan en strict a los 24 baselines del paper.
- **Gauge**: permutación, orientación (con −I) y escala de corriente son simetrías exactas del
  evaluador (DESC, 1e−15). **Desplazar el origen de `t` no lo es** (rejilla fija de 200 puntos).
- **Multimodalidad real**: 0.59 a de distancia mediana entre soluciones de la misma frontera con
  requisitos casi iguales (1.68 a entre fronteras distintas).
- **Espectro**: las bobinas caen ~1.7× por modo; el escalado 1.2^q es mucho más plano.
- **Bloque B**: los baselines del paper **sí están** en los resultados (24 envíos). Toda instancia
  fixed la resuelve algún envío; el núcleo duro es de los puros (51 % sin resolver por ningún
  puro). La dificultad pura la explica el objetivo ε (Spearman 0.79; AUC 0.94). Correlación de
  fallos puro–puro 0.34 vs. puro–híbrido 0.09; la unión de los 12 puros (0.490) ≈ el mejor (0.487).
  El 62 % de los fallos del mejor puro son solo ε, con violación mediana 0.59; solo el 8 % está a
  menos del 10 %. Top-2 del ranking robusto; 3–10 indistinguibles.
- **Incidente: «paradas» de DESC que eran suspensiones del portátil.** El primer lanzamiento corrió
  todos los experimentos DESC en un solo proceso: ~90 evaluaciones a ~5 s cada una y luego, en
  apariencia, ~9 h casi sin progreso. Se interpretó primero como *swap thrashing* y la sesión
  principal detuvo el proceso (con permiso de Miguel; 204 filas de la escalera y 15 de gauge ya
  guardadas, nada perdido gracias al checkpoint JSONL). **La causa real fue la suspensión por
  inactividad de KDE**: `journalctl` muestra suspensiones 12-01 23:59→12-02 06:51, 07:24→16:04 (las
  «9 h») y 16:47→19:38; el reloj monotónico del script (que no avanza en suspensión) marcaba
  minutos donde el reloj de pared marcaba horas. **Lección:** ante una «parada», mirar
  `journalctl | grep "PM: suspend"` y comparar reloj de pared con reloj monotónico; para trabajos
  largos, portátil enchufado y suspensión desactivada. **Aun así, la memoria es un límite real**:
  un proceso DESC crece ~35 MB por evaluación (cachés JAX/DESC por equilibrio) y llegó a ~4 GB
  (1.8 GB residentes + 1.7–2.3 GB en swap tras 50 evaluaciones), con ~1.8–3 GB libres con el
  escritorio abierto. Por eso se añadió la ejecución por bloques en procesos nuevos (D-025):
  `desc_experiments.py --max-jobs N` + `scripts/fase1/run_desc_chunks.sh` (bloques de 25, log con
  hora y memoria entre bloques, reanudable desde los JSONL).
- **Interrupción 2026-12-02 → 2026-12-12.** La sesión de Claude Code se cerró hacia las 19:55 del
  2026-12-02 con la escalera en 323/360 (el bloque en curso quedó en 10/25; nada se perdió) y sin
  haber lanzado aún `midpoint` ni `sensitivity`. Se reanudó el 2026-12-12 con el portátil enchufado y
  un bloqueo de suspensión (`systemd-inhibit`, 6 h) puesto por la sesión principal, en bloques de 25
  (`run_desc_chunks.sh 25 ladder midpoint sensitivity`), con caja de tiempo de ~2 h de pared.
  Observación al reanudar: las últimas instancias de la escalera (N_FP = 5, N_C = 7: 70 bobinas en el
  toro) son las más pesadas; la compilación JIT de esa forma llevó el proceso a ~5 GB de pico
  (RSS + swap ~7.7 GB momentáneamente) y luego cada evaluación tardó ~30 s (frente a ~6 s en
  fixed_shape) mientras sus páginas volvían del swap. Se dejó continuar porque eran pocas (37) y los
  experimentos siguientes son de forma fija (N_FP = 3, N_C = 5), mucho más ligeros. La parte DESC
  restante (37 de la escalera + 60 del punto medio + 264 de sensibilidad) terminó en 67 min de
  pared (14:18–15:25), sin reducir las muestras del diseño.
- **Coste total de DESC de la fase**: 699 evaluaciones (15 gauge, 360 escalera, 60 punto medio, 264
  sensibilidad), 0 errores, 1.8 h de cómputo DESC; mediana 4–6 s por evaluación (fixed), hasta
  ~30 s en N_FP = 5 / N_C = 7; picos de memoria 2.7–5.1 GB por proceso.
- **Escalera trivial** (validación propia, 60 fixed + 60 variable sin 3×5, 20 por estrato): círculos
  S̄ 0.045 / strict 0/60 (fixed), 0.111 / 5/60 (variable); coilset medio 0.023 / 1/60 y 0.086 / 3/60;
  vecino más próximo 0.062 / 1/60 y 0.120 / 2/60; REGCOIL de la misma muestra 0.039 / 1/60 en ambos;
  solución DESC de la misma frontera con requisitos cercanos 0.495 / 4/60 y 0.396 / 2/60. **Cero
  aciertos estrictos en tight/medium en los cuatro primeros peldaños.** Incluso con la frontera
  verdadera, una solución «parecida» casi nunca domina a la referencia (7.6 % en todo el train fixed).
- **Punto medio** (30 pares con requisitos casi idénticos, 60 evaluaciones): S̄ 0.30, 1/60 strict
  (IC 95 % 0.3–8.9 %); viola κ 70 %, d_CC 68 %, ε 62 %. Promediar soluciones no da una solución.
- **Sensibilidad** (24 instancias fixed, 264 evaluaciones): S mediano 0.997 / 0.980 / 0.908 / 0.539
  con desplazamientos RMS de 0.05 / 0.5 / 1.5 / 4.9 mm (R = 1 m); strict 50 % ya con 0.05 mm y 0/24
  con 0.5 mm ⇒ **copiar la referencia no da factibilidad estricta**: hay que apuntar dentro con
  ~2 % de margen. Corrientes: 1 % de ruido relativo → ε ±1.2 %, strict 38 %. Modos |n| ≥ 5 dañan
  κ ~10× más que |n| ≤ 2 a igual desplazamiento.

### Ideas (backlog)
- Usar los 13,433 coilsets DESC sin métricas (celdas (3,7) y (5,8)) como datos extra calculándoles
  las métricas (A4), en el cluster.
- Plantilla física para A6: los círculos de *clearance* ya cumplen d_CP; predecir un residuo.
- Explicar la «distancia de Chamfer» en unidades de a como métrica de diversidad para A5.
- Preguntar a los organizadores si el estrato loose con objetivos degenerados es intencionado
  (feedback sobre el benchmark, ROADMAP §8.3).

### Preguntas abiertas
- [ ] Corriente total: |I|·2·N_FP·N_C tiene mediana 10.3 MA con B0 ≈ 1 T, el doble de la
  estimación ingenua de Ampère (5 MA); sin consecuencias para el score (ε es invariante a la
  escala), pero no lo entendemos aún.
- [ ] ¿Las métricas `regcoil_metrics/*` se calcularon con el mismo código que las DESC? (se asume).
- [ ] ¿Qué fracción exacta del hueco puro–híbrido se debe a d_CC (19 % de las instancias del hueco)?
- [ ] Los círculos dan 0/20 strict en el loose de nuestra validación fixed frente al 17.9 % del eval
  oficial (p ≈ 0.02 si la tasa fuese la misma): ¿muestreo o un loose menos degenerado en validación?

### Próximos pasos
- [ ] Miguel: revisar `docs/reports/01_fase1_informe.pdf`, reproducir al menos un script y hacer el
  test de Feynman de la Fase 1.
- [ ] Sesión principal: revisar y commitear (código, configs, informes, ROADMAP, CLAUDE.md).
- [ ] Fase 2: reproducir un baseline del paper y la receta pura `phanerozoic/direct` /
  `petro-popov` como línea base L3, evaluando en el split de validación propio.

### Modelo(s) de Claude usados
- Opus 5.5, subagente de la Fase 1 (sin subagentes propios).

---

## Entrada 9 — 2026-12-12 — Colab autónomo por MCP alojado, revisión de la Fase 1 y commits

**Fecha:** 2026-12-02 → 2026-12-12
**Sesión / Fase:** sesión 5 (sesión principal en el PC Ryzen); infraestructura de cómputo + cierre de la Fase 1
**Commits:**

| Hash | Mensaje |
|---|---|
| `3ba4b37` | build: add phase-1 dev dependencies and pytest markers |
| `de461e7` | feat(data): pinned data loaders, exact tracks/strata and own validation split |
| `2c238d9` | feat(analysis): vectorised score, Fourier-coil geometry and DESC runner |
| `b064ab9` | feat(scripts): reproducible phase-1 analysis scripts |
| `438fd96` | docs(reports): phase-1 EDA and public-results reports with PDF |
| `660598e` | fix(scripts): end phase-1 numbers JSON files with a newline |
| `95eff1d` | feat(colab): hosted Colab MCP helper, runtime bootstrap and guide |

Más el commit que añade esta entrada (ROADMAP v1.5, `CLAUDE.md`, Entradas 8–9).

### Qué se hizo
- **Organización del trabajo.** Miguel pidió dos subagentes en paralelo: uno (Sonnet 5, esfuerzo
  máximo) para dejar Colab utilizable de forma autónoma y otro (Opus 5.5, esfuerzo alto) para
  ejecutar toda la Fase 1 (Entrada 8). La sesión principal respondió sus preguntas, vigiló el
  progreso, revisó los entregables y hace los commits.
- **Colab por el endpoint MCP alojado de Google** (`https://colaboratory.googleapis.com/mcp`):
  Google Cloud CLI sin sudo solo para el login; credenciales ADC con el scope `colaboratory` y el
  proyecto de cuota `coilgen-colab` (gratis, sin facturación, solo la API de Colab habilitada); el
  MCP `colab` registrado en Claude Code a nivel de usuario con `headersHelper`
  (`scripts/colab/colab_mcp.py headers`), que entrega un token fresco en cada conexión, así que no
  hay que renovar nada a mano. Helper de biblioteca estándar (`scripts/colab/colab_mcp.py`) y
  `bootstrap.sh` (clona el commit fijado y hace `uv sync --locked` en el runtime). Guía completa con
  límites medidos en `docs/COLAB.md`.
- **Prueba de que sirve:** en una T4 del plan gratuito, tests del repo y `check_env.py` con
  S = 1 PASS; JAX con GPU instalando `jax[cuda12]` (la misma versión que `uv.lock`) solo en el venv
  del runtime, sin tocar el lock. Esto adelanta lo que D-017 había pospuesto a la Fase 2.
- **Revisión de la Fase 1** por la sesión principal: `uv sync --locked`, `pytest` (24 passed,
  2 deselected `network`), `scoring_test.py` de upstream (41 passed) y `pre-commit` en verde; cifras
  del informe contrastadas con `numbers_*.json`; PDF revisado (18 páginas, 728 KB) sin marcadores
  pendientes. Único arreglo: los `numbers_*.json` se escribían sin salto de línea final y el hook
  `end-of-file-fixer` bloqueaba el commit (`660598e`).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-019 | **Colab autónomo por el endpoint MCP alojado**, con ADC + `headersHelper`, en el plan gratuito y sin facturación. Reglas: solo datos y código públicos en el runtime, ningún token (los *Secrets* de Colab no funcionan por API); trabajos de más de ~5 min como procesos desacoplados con checkpoints; borrar solo runtimes creados por nosotros; `delete_runtime` sigue pidiendo confirmación. Las reglas de permisos (`docs/COLAB.md` §8) se aplican solo con la aprobación de Miguel. | Es la única vía sin pasos manuales: el servidor local `colab-mcp` necesita un cuaderno abierto en el navegador. Las credenciales se renuevan solas. | Servidor MCP local con navegador (no autónomo); cuadernos manuales (Miguel tendría que intervenir); cloud de pago. |

### Discusiones y hallazgos
- **Límites medidos del plan gratuito:** CPU, T4 (15 GB) y TPU v5e-1 elegibles; **un runtime a
  la vez** (`FAILED_PRECONDITION` con dos); creación de 4 s a 2.5 min; ~1 MB/s de transferencia.
  **Google corta cada llamada a ~300 s** (HTTP 502), no a los 600 s documentados: el código sigue
  corriendo y se reengancha con el mismo `executionId`.
- **Incidente y diagnóstico erróneo (mío).** El 12-02 los dos subagentes parecían colgados durante
  horas. Diagnostiqué *swap thrashing* y, con permiso de Miguel, detuve el proceso DESC. La causa
  real era la **suspensión por inactividad de KDE** (`journalctl | grep "PM: suspend"`): con el
  portátil dormido, los trabajos locales se congelan y Colab recicla los runtimes sin cliente (los 3
  runtimes T4 de la prueba habían desaparecido al despertar). Corregí el diagnóstico ante Miguel y
  ante ambos agentes. **Lección:** ante una «parada», comparar reloj de pared con reloj monotónico y
  mirar el journal antes de culpar a la memoria; para trabajos largos, portátil enchufado y
  `systemd-inhibit --what=sleep:idle` (se usó un bloqueo de 6 h al reanudar). El helper ahora tiene
  plazos de reloj de pared y comprueba que el runtime existe antes de esperar.
- **Interrupción 12-02 → 12-12:** Claude Code se cerró hacia las 19:55 del 12-02 con ambos agentes a
  medias. El de Colab ya había terminado lo esencial (solo faltaba medir la vida de un runtime
  inactivo con el PC despierto). El de la Fase 1 se reanudó el 12-12 y la cerró (Entrada 8).

### Próximos pasos
- [x] Miguel: aprobar las reglas de permisos de Colab. **Hecho el 2026-12-12**: Miguel decidió permitir
  **todas** las herramientas (incluida `delete_runtime`) y los subcomandos de runtimes del helper; las
  añadió él a `~/.claude/settings.json` (Claude Code impide que el agente edite sus propios permisos).
  Verificado: `get_subscription` y `list_runtimes` sin confirmación. Detalle en `docs/COLAB.md` §8.
- [ ] Medir cuánto vive un runtime inactivo con el PC despierto (`docs/COLAB.md` §10).
- [ ] Miguel: leer `docs/reports/01_fase1_informe.pdf`, reproducir un script y hacer el test de
  Feynman de la Fase 1; pendientes de la Fase 0 (`docs/COMPUTE.md`, pregunta a los organizadores).
- [ ] Fase 2: reproducir un baseline del paper y la receta pura más fuerte como línea base L3, en el
  split de validación propio; entrenamiento en la T4 de Colab.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal; revisión y commits). Subagentes: Sonnet 5 con esfuerzo máximo
  (Colab) y Opus 5.5 con esfuerzo alto (Fase 1).

---

## Entrada 10 — 2026-12-13 — Lectura del informe de la Fase 1: dudas de Miguel y referencias degeneradas

**Fecha:** 2026-12-12 → 2026-12-13
**Sesión / Fase:** sesión 5 (sesión principal en el PC Ryzen); revisión de la Fase 1 por Miguel
**Commits:** el que añade esta entrada (ROADMAP v1.6).

### Qué se hizo
- Miguel lee `docs/reports/01_fase1_informe.pdf` y resuelve dudas con Claude, sección a sección
  (§2, §4.1–4.4): qué es cada dataset y cómo se enlazan por ids, qué son las `desc_metrics` y por
  qué los objetivos son lo logrado y no lo pedido, train/eval oficial frente al split de validación
  propio, qué es una instancia, la fórmula del score y los estratos.
- Dos cálculos nuevos para responder (no estaban en el informe):
  - **Los 13,433 coilsets DESC sin métricas** están casi todos (98 %) en dos celdas enteras:
    (N_FP, N_C) = (3, 7) con 10,463 y (5, 8) con 2,701; los 269 restantes repartidos. 12,726 en train,
    707 en eval. Parece un cálculo de métricas que no se corrió para esas celdas (hipótesis; Proxima no
    lo explica). Recuperarlos (A4) cuesta ~13k evaluaciones DESC: Colab o cluster.
  - **Cumplimiento del requisito sorteado por estrato** (track variable, train + eval, 54,636 filas
    por estrato):

    | Estrato | d_CC | d_CP | κ | (con 5 % de tolerancia: d_CC / d_CP / κ) |
    |---|---|---|---|---|
    | tight | 26 % | 84 % | 9 % | 75 / 97 / 51 % |
    | medium | 35 % | 60 % | 12 % | 64 / 77 / 49 % |
    | loose | 43 % | 22 % | 22 % | 49 / 32 / 45 % |
    | todos | 35 % | 55 % | 14 % | 63 / 68 / 48 % |

    En `loose` DESC casi nunca respeta d_CP: es donde «pega» las bobinas al plasma.

### Discusiones y hallazgos
- **Referencias degeneradas del estrato `loose`** (picos en d_CP ≈ 0, d_CC ≈ 0, a·κ enorme y
  ε ≈ 100 % en `a2_targets_by_stratum.png`): son optimizaciones DESC fallidas, que caen en `loose`
  porque ese estrato agrupa el tercio con peor error de campo. Como instancias del examen son
  triviales (objetivos laxos). Como **ejemplos de entrenamiento supervisado son dañinos**: enseñan a
  imitar bobinas con quiebros o pegadas al plasma. Miguel insiste en que lo prioritario es que el
  modelo aprenda física correcta, así que **hay que tratarlas**, no ahora sino al llegar a esa parte.
  Opciones:
  - **A. Filtrar** las referencias degeneradas del entrenamiento (umbrales a fijar con datos, p. ej.
    d_CP < 0.05 a, a·κ ≥ 10, ε ≥ 50 %). Simple; riesgo: elegir mal los umbrales.
  - **B. Bajar su peso** en la pérdida. Suave, pero siguen enseñando algo malo.
  - **C. Usar sus objetivos y no su bobina:** en esas filas se quita el término supervisado
    (distancia a la bobina de referencia) y se conserva solo la pérdida física, que mide las
    violaciones de los 4 objetivos sobre la bobina que predice el modelo. El modelo aprende a dar una
    bobina buena, que cumple de sobra esos objetivos laxos, sin copiar la mala. Requiere la pérdida
    física (Fase 4).
  - Recomendación de Claude: A en la Fase 2 (con el filtro de Proxima,
    `baseline_labels/used_for_ml_baseline`, como primer candidato a revisar) y C en la Fase 5.
    **Sin decidir:** queda como tarea en el ROADMAP v1.6 (Fases 2 y 5) y se registrará como D-NNN.

### Próximos pasos
- [ ] Miguel: seguir con el informe (§4.4 en adelante) y el test de Feynman de la Fase 1.
- [ ] Fase 2: decidir A/B con el split de validación (tarea del ROADMAP).
- [ ] Fase 5: probar C frente a la opción elegida (tarea del ROADMAP).

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 11 — 2026-12-14 — D-026: entrenar con la geometría real, evaluar con la rejilla oficial

**Fecha:** 2026-12-14
**Sesión / Fase:** sesión 5 (sesión principal en el PC Ryzen); lectura del informe de la Fase 1 (§4.4)
**Commits:** el que añade esta entrada (ROADMAP v1.7, `CLAUDE.md`).

### Qué se hizo
- Discusión de la §4.4 (simetrías gauge). La pregunta de Miguel: si desplazar el origen de `t` no
  cambia la curva, preocuparse por la rejilla de 200 puntos del evaluador ¿no es sobreajustar a la
  métrica en vez de aprender la física y la matemática reales? Claude corrige su recomendación
  anterior («usar la misma rejilla de 200 puntos para la pérdida física»).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-026 | **Matiza D-021.** Las pérdidas de **entrenamiento** miden κ y las distancias de forma **independiente del origen de `t`** (muestreo denso o desplazamiento aleatorio de `t` en cada paso, que actúa como aumento de datos). La **rejilla fija de 200 puntos** del evaluador se usa solo para **evaluar** (paridad, reportes). La diferencia entre curva real y rejilla (≲ 0.8 %) la cubre el margen de ~2 % por métrica (§4.8 del informe). La salida del modelo sigue la convención de origen del dataset (no se canonicaliza). | Muestrear no puede ver más de lo que hay: κ_max muestreada ≤ κ_max real y distancia mínima muestreada ≥ distancia real. Por tanto, si la curva **real** cumple los objetivos, cumple en **cualquier** rejilla de 200 puntos, empiece donde empiece `t`: respetar la física garantiza aprobar la métrica. Entrenar contra la rejilla fija enseñaría a esconder curvatura entre los puntos de muestreo (ley de Goodhart; la referencia DESC ya está «ajustada a la rejilla»), lo que además es un defecto de ingeniería real (deformación del cable superconductor). | Entrenar con la rejilla fija del evaluador (sobreajuste al instrumento de medida); canonicalizar el origen de `t` (descartado en D-021). |

### Discusiones y hallazgos
- Hay dos partes del modelo: la pérdida física con medición independiente del origen es invariante
  por construcción (ahí el modelo aprende que el origen no importa); la salida tiene que elegir un
  representante, y con el término supervisado aprende la convención del dataset (heredada de
  REGCOIL), que es una elección de coordenadas y no algo antifísico. Si hiciera falta, D-021 deja
  abierta una pérdida geométrica auxiliar invariante al origen (mejor desplazamiento de `t` entre la
  curva predicha y la de referencia), para probar en la Fase 5.

### Próximos pasos
- [ ] Fase 4: implementar los dos modos de medida y medir la brecha rejilla–continuo (tarea en el
  ROADMAP v1.7).

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 12 — 2026-12-14 — D-027: d_CP con signo en la pérdida física

**Fecha:** 2026-12-14
**Sesión / Fase:** sesión 5 (sesión principal en el PC Ryzen); lectura del informe de la Fase 1 (§5.3)
**Commits:** el que añade esta entrada (ROADMAP v1.8, `CLAUDE.md`).

### Qué se hizo
- Discusión de la §5.3 del informe (dificultad real por instancia) y de la §B3 de
  `docs/reports/01b_public_results.md`: en el 61 % (fixed) y el 48 % (variable) de las instancias
  que el baseline de círculos resuelve con factibilidad estricta, el círculo de radio 0.3 R0 corta la
  sección del plasma. La d_CP del evaluador es una distancia mínima **sin signo** y calculada en una
  rejilla, así que no distingue una bobina fuera del plasma de una que lo atraviesa; con objetivos
  d_CP degenerados (< 0.05 a, típicos de `loose`) esas bobinas «cumplen».

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-027 | **La d_CP de nuestras pérdidas de entrenamiento lleva signo**: positiva fuera del plasma, negativa dentro, de modo que una bobina que cruza la frontera produce una violación grande. La d_CP sin signo del evaluador se conserva solo para evaluar (paridad, reportes), como en D-026. Tarea en la Fase 4 del ROADMAP v1.8, con un test: los círculos que cortan la sección dan d_CP < 0. | Con la métrica sin signo, el modelo podría aprender que atravesar el plasma «sale gratis» en las instancias con objetivos d_CP degenerados. Una bobina dentro del plasma es físicamente inaceptable, y el objetivo del proyecto es un modelo con sustento físico (D-018), no uno que explote huecos de la métrica. Idea propuesta por Claude y aprobada por Miguel. | Usar la d_CP sin signo del evaluador también para entrenar (deja abierto el hueco); confiar en que el filtrado de referencias degeneradas (Entrada 10) baste (no protege frente a las salidas del propio modelo). |

### Próximos pasos
- [ ] Fase 4: implementar la d_CP con signo y su test (ROADMAP v1.8).
- [ ] Comunicar el defecto a los organizadores como feedback del benchmark (ROADMAP §8.3), cuando
  Miguel haga sus preguntas pendientes.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 13 — 2026-12-15 — Cierre de la Fase 1 (M1) y traspaso a la Fase 2

**Fecha:** 2026-12-15
**Sesión / Fase:** sesión 5 (sesión principal en el PC Ryzen); cierre de la Fase 1
**Commits:** el que añade esta entrada (ROADMAP v1.9); tag `v0.1.0` (hito M1).

### Qué se hizo
- Miguel terminó de revisar `docs/reports/01_fase1_informe.pdf` con Claude, sección a sección
  (§2, §4.1–§4.9, §5.3–§5.8; §6–§8 resumidas). De la revisión salieron D-026 y D-027 y la discusión
  sobre las referencias degeneradas de `loose` (Entradas 10–12).
- **Fase 1 cerrada por decisión de Miguel**, que prefiere avanzar con el proyecto: todos los
  puntos técnicos de la *Definition of Done* están cumplidos; quedan **diferidos a Miguel**, sin
  bloquear nada, el test de Feynman de la Fase 1 (y el de la Fase 0) y reproducir él mismo un script
  de `scripts/fase1/`. Hito M1 cumplido (fecha tentativa 2026-12-21) y marcado con el tag `v0.1.0`.
- La Fase 2 se arrancará **en otra instancia de Claude**; esta sesión no la inicia.

### Notas de traspaso para la Fase 2
- Leer primero: ROADMAP §4 «Fase 2»; BITACORA Entradas 8–13; informe §7 (los puntos 5, 6 y 9
  están matizados por D-026, D-027 y la variación del factor espectral entre coilsets); `docs/COLAB.md`.
- Cómputo: PC Ryzen (DESC por bloques de ≤ 25 en procesos nuevos, D-025; vigilar suspensiones);
  Colab gratuito (T4, un runtime, MCP con permisos ya concedidos, D-019); **sin cluster todavía**.
- Cuentas: Miguel tiene Hugging Face y W&B; hay que **pedírselas cuando se vayan a usar** (envío
  al leaderboard, seguimiento de experimentos). Nunca enviar tokens a un runtime de Colab.
- `examples/run_benchmark_scoring.py` de upstream está roto en nuestro pin: usar
  `scripts/quickcheck_score.py` / `coilgen.analysis.desc_runner` y `coilgen.analysis.scoring`.
- Tarea de la Fase 2 ya registrada: decidir el tratamiento de las referencias degeneradas
  (opción A frente a B, Entrada 10).

### Ideas (backlog)
- En el harness de la Fase 2, reportar además **comprobaciones físicas** que el benchmark no mide
  (bobina que atraviesa el plasma, D-027; bobinas que se cruzan entre sí; longitud total y torsión),
  para poder afirmar plausibilidad física y no solo «pasa la métrica» (D-018). Sin decidir.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 14 — 2026-12-15 — Fase 2 (I): métricas en JAX con paridad exacta, harness y pipeline de entrenamiento

**Fecha:** 2026-12-15
**Sesión / Fase:** sesión 6, Fase 2 (etapas 0–2 y código de las etapas 3–6 del plan aprobado)
**Commits** (rama `feat/fase2`):

| Hash | Mensaje |
|---|---|
| `0caa338` | build: add onnxruntime and jax2onnx as dev dependencies |
| `f619bcc` | fix(analysis): realign rows of the October paper-baseline submissions; phase-1 errata |
| `d4759e6` | feat(physics): JAX metrics at machine-precision parity with the official evaluator |
| `a23270f` | docs: leaderboard snapshot 2026-12-15 |
| `6b74079` | feat(colab): GPU runtime setup script |
| `eabcbed` | feat(training): paper baselines and physics-informed recipe in JAX |
| `926da55` | feat(eval): evaluation harness with physics and DESC backends |
| `b28caf2` | feat(scripts): train-and-evaluate launcher |
| `38dcf01` | feat(export): contract-conforming ONNX export with JAX parity check |
| `9daf45e` | perf(physics): lean inside-plasma test; fix float32 test constant |

### Qué se hizo
- **Plan de la Fase 2** aprobado por Miguel, con cuatro decisiones suyas (D-028 a D-031).
- **`coilgen.physics`**: las cuatro métricas del benchmark en JAX, diferenciables. **Puerta P1 superada**:
  en 2,448 referencias del train (las 17 celdas N_FP × N_C y los tres estratos) el error relativo
  máximo frente a DESC es 2.2e−5 en geometría y 1.5e−11 en ε (medianas ~1e−14); en 1,500 coilsets de
  envíos públicos, 5e−6, con 100 % de acuerdo en la decisión strict. Coste: ~0.1 s por instancia fixed
  en la T4 de Colab y ~2.5 s en el PC Ryzen. Cifras en `figures/fase2/numbers_parity.json`.
- **`coilgen.eval`** (subagente Opus): conjuntos `dev-300`, `val-full` y `test`, bootstrap por fronteras,
  comparación pareada, caché y backends `physics` y `desc`. Reproduce los scores publicados con
  |ΔS| ≤ 5e−8 en los 5 envíos probados.
- **`coilgen.training`**: baselines del paper (salidas y pérdida iguales a las de upstream con los mismos
  pesos, testado) y receta física de `phanerozoic/direct` en JAX. Control contra su `physics.py` en
  PyTorch: término de campo igual a 1e−6, gradientes con coseno ≥ 0.9985; la diferencia en geometría
  (≤ 0.5 %) se explica sobre todo por su radio menor (polígono de 64 lados).
- **`coilgen.export`** (subagente Sonnet): ONNX con el contrato del leaderboard; error JAX–ONNX ≤ 1.4e−6.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-028 | **El núcleo de `coilgen.physics` se adelanta de la Fase 4 a la Fase 2** (modo evaluación y modo entrenamiento, con paridad). La Fase 4 conserva convergencia en resolución, estudio del margen y derivaciones de Miguel. Lo escribe Claude, incluido `curves.py`. Decisión de Miguel. | La receta pura fuerte que exige la Definition of Done necesita una pérdida física; además, evaluar miles de instancias pasa de horas a minutos. | Que Miguel escribiera `curves.py` antes (bloqueaba la fase); dejar la receta fuerte para la Fase 5. |
| D-029 | **La receta `phanerozoic/direct` se reproduce en dos versiones**: fiel (64 puntos fijos por bobina, d_CP sin signo) y con D-026/D-027. La fiel es una excepción declarada a la regla de no entrenar con rejilla fija: es la línea base de un tercero, no nuestro modelo. Decisión de Miguel. | Separa los errores de reproducción del efecto de nuestros cambios y mide cuánto cuestan o aportan. | Solo una de las dos. |
| D-030 | **Sin envío al leaderboard por ahora.** El criterio «score oficial ≈ score local» se comprueba pasando los ONNX públicos por nuestro harness y comparando con lo publicado, instancia a instancia. Decisión de Miguel. | Valida el harness contra números oficiales sin publicar nada. | Enviar un baseline como prueba de fontanería. |
| D-031 | **W&B offline** más JSON local en cada run; se sincroniza cuando Miguel haga `wandb login`. Decisión de Miguel. | A Colab no se le pueden pasar tokens (D-019). | Solo JSON. |

### Discusiones y hallazgos
- **La rejilla del evaluador es de 401 puntos por bobina y 161×161 en la superficie**, no 200 y 80×80:
  en DESC, `LinearGrid(N=200)` son 2N + 1 nodos. Corregido en CLAUDE.md, ROADMAP e informes de la
  Fase 1. No afecta a D-021 ni a D-026 (sus efectos se midieron con DESC).
- **Convención de θ en DESC.** DESC usa −θ o θ + π según el sentido de giro de la sección; con 161
  nodos (impar), θ + π desplaza la rejilla medio espaciado y cambia d_CP hasta ~6e−4 (un 41 % en un
  caso de bobina que cruza el plasma). Sin tenerlo en cuenta no había paridad en d_CP.
- **Error de la Fase 1, corregido.** La alineación instancia ↔ fila de los resultados públicos se dio por
  «exacta» habiéndola comprobado solo con el envío de círculos. Los 22 envíos del 2026-10-16 (baselines
  del paper) usan otro orden dentro de cada frontera (quicksort inestable de pandas). Detectado porque
  las métricas nuevas coincidían a 1e−13 en unos envíos y fallaban en otros. Cifras regeneradas:
  correlación de fallos entre puros 0.34 → 0.38; unión de puros 0.490 → 0.487 (= el mejor). Ninguna
  conclusión cambia. Lección: comprobar una alineación en todas las fuentes, no en una.
- **El 43 % de las referencias `loose` de fixed atraviesan el plasma** (38 % en variable; ~0 % en tight y
  medium). El filtro de Proxima las elimina todas. Dato para la decisión A/B (Entrada 10).
- **Los baselines del paper reciben el objetivo de curvatura en escala lineal y sin acotar**: con un
  objetivo degenerado (a·κ = 27,698) la red extrapola hasta bobinas de cientos de metros.
- **Incidente: suspensión del portátil** (12:23 → 13:10, enchufado). Colab borró la T4 y se perdió una
  prueba de paridad a medias (repetida). Causa: solo algunos comandos llevaban `systemd-inhibit`.
  Arreglo, a petición de Miguel: KDE ya no suspende por inactividad con corriente
  (`~/.config/powerdevilrc`, `AutoSuspendAction=0`), bloqueo para toda la sesión y copia periódica de
  resultados (`scripts/colab/watch_job.sh`).
- **Usos del split `test` (solo validación del harness con modelos públicos ya publicados):** 12 a 40
  instancias de `direct@083eae4`, `direct@dfbb872`, `circle-baseline`, `mlp_DHm` y `direct-phys-resmlp`, y
  300 por envío en la prueba de paridad. Ninguna decisión de modelado usa esos números.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal); subagentes: Opus (harness) y Sonnet (exportación ONNX).

---

## Entrada 15 — 2026-12-15 — Fase 2 (II): baselines entrenados y piloto de la receta fuerte

**Fecha:** 2026-12-15
**Sesión / Fase:** sesión 6 (continuación), Fase 2 (etapas 3–5)
**Commits** (rama `feat/fase2`):

| Hash | Mensaje |
|---|---|
| `e7f5d91` | feat(fase2): reference-quality study, ablation configs, job watcher, journal entry 14 |
| `c704580` | feat(models): convert upstream baselines; script to train with upstream's loop on our split |
| `6c228b4` | feat(scripts): pilot and ablation queues |
| `b3e0fb1` | feat(training): gradient evening for the physics recipe; 100k-step pilot queue |

### Qué se hizo
- **Baselines del paper** (3 seeds, `val-full`; variable con 2,000 instancias). Media ± desviación entre seeds:
  ResMLP S 0.073 ± 0.006, strict 3.8 ± 0.2 % (paper, en `test`: 0.076 ± 0.017, 3.8 ± 0.6 %); MLP 0.060 ± 0.003,
  2.1 ± 0.1 % (0.067 ± 0.002, 2.6 ± 0.4 %); PerCoilMLP 0.079 ± 0.005, 2.9 ± 0.15 % (0.082 ± 0.005, 2.5 ± 0.1 %).
  La puerta P2 se decide en `test`, al final.
- **Piloto de la receta fiel** (1 seed, 20,000 pasos, 512 instancias de validación): strict 30.3 / 33.6 / 32.8 %
  con 0 / 25 / 50 % de fronteras mezcladas (IC 95 % ≈ ±4 puntos). Por debajo del 43.9–48.7 % público.
- **`physics.even`**: opción `--even` del código original (iguala el tirón de la pérdida sobre las salidas).
  Probada contra una transcripción de su código; con `none` los pesos son idénticos a los de antes.

### Discusiones y hallazgos
- **Consulta P3.** Los autores de `direct` no publican las opciones de sus envíos. Su código tiene tres que el
  piloto no usó (`--init`, `--even`, `--teach`) y el número de pasos es libre. Miguel aprueba dos pruebas de 100,000
  pasos con 50 % de mezcla, sin y con `--even full` (1 seed, solo validación).
- Sin mezcla hay sobreajuste: la pérdida de entrenamiento baja de 1.8 a 0.8 desde el paso 12,000 y strict no mejora.
- **Red:** el servidor de ficheros de Hugging Face (`us.aws.cdn.hf.co`) dejó de responder desde el PC Ryzen entre las
  ~15:08 y las 16:07; volvió solo.
- **DESC real frente a nuestras métricas** en 50 predicciones de baselines (25 ResMLP, 25 PerCoilMLP): error relativo
  ≤ 5e−11 y la misma decisión strict en todas. Coste en el PC Ryzen: mediana ~8 s por instancia más la compilación.
  En variable, un bloque de 25 agotó la RAM en la última instancia (pico 4.8 GB): usar `CHUNK=12`.
- **Ablation de referencias (ResMLP, `val-full`, 3 seeds; peso 0.1 con 1 seed).** S / strict sobre todas las instancias:
  sin filtro 0.071 / 3.4 %; Proxima 0.073 / 3.8 %; Proxima + umbrales 0.137 / 7.1 %; peso 0.1 0.071 / 3.6 %.
  **Toda la mejora viene de los objetivos degenerados** (456 de 2,755): en los 2,299 sanos, umbrales − Proxima =
  −0.001 en S (IC 95 % [−0.004, 0.002]) y +0.04 puntos en strict ([−0.05, 0.16]; corregido en la Entrada 16). Cruces con el plasma: 12.2 % → 3.6 %.
- **El 99 % de los aciertos strict del ResMLP son objetivos degenerados.** El strict total apenas mide diseño de
  bobinas en estos baselines. En `dev-300` (ponderado), el piloto con 50 % de mezcla cumple el 20 % de los sanos (IC 95 %
  14–26 %) y el ResMLP, ninguno. Desde ahora todo resultado se da en total y en objetivos sanos.
- **Colab retiró la T4 a las ~4 h** (17:10) y no concede otra por ahora. Sin ejecutar: las dos pruebas de 100,000 pasos, el
  control del MLP con el código original y dos evaluaciones de la variante de peso 0.1.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-032 | **Los entrenamientos supervisados propios usan el filtro de Proxima más nuestros umbrales** (`rows: proxima_thresholds`; fuera si d_CP < 0.05 a, d_CC < 0.02 a, a·κ ≥ 10 o ε ≥ 50 %). Es **provisional**: se vuelve a comprobar en la Fase 5 con nuestro modelo, frente a la opción C y al filtro de Proxima solo, mirando los objetivos sanos. Los baselines del paper siguen con el filtro de Proxima y la receta `direct`, con sus filas originales. Decisión de Miguel, con la revalidación a propuesta suya. | No empeora en los objetivos sanos, reduce las bobinas que cruzan el plasma y quita solo un 0.8 % más de filas. No se adopta por la subida de S, que es un efecto de los objetivos triviales. | Sin filtro; filtro de Proxima solo; bajar el peso a 0.1 (sin ventaja en 1 seed). |

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 16 — 2026-12-16 — Fase 2 (III): confirmación con DESC y bloqueo de los aceleradores de Colab

### Commits
| Hash | Descripción |
|---|---|
| `727ca1f` | feat(training): support Colab TPUs; accelerator precision check |
| `4e72b6c` | docs: journal entry 16; accelerator quota seen on Colab |
| `fa82f93` | feat(scripts): final recipe runs over several Colab sessions |
| `d873a95` | feat(scripts): run the final recipe trainings on Kaggle |
| `4b0ebe1` | fix(eval): paired comparison of strict rates averaged over seeds |
| `cd37a54` | feat(scripts): Kaggle jobs for the paper's MLP with both training loops |
| `f1f69d1` | feat(training): early stop without changing the schedule; Kaggle test-scoring jobs |
| `4a1d99d` | feat(scripts): DESC jobs on Kaggle CPU machines |
| `d7255e5` | docs: journal entry 16, test results and gates P2/P3 |
| `af4038d` | feat(scripts): Phase 2 results, figures and make targets |
| `f4cbd29` | docs: ROADMAP v2.0, project guide and README after Phase 2 |
| `ee5f0a6` | fix(configs): recipe configs carry the options of the final runs |
| `7232c51` | docs: Phase 2 report, corrected after a cold review |

### Qué se hizo
- **Baselines confirmados con DESC** (100 instancias cada uno). En las 284 comparables con nuestras métricas de Colab,
  la decisión strict es la misma y S difiere ≤ 1e−5. Límite: casi no hay aciertos strict en esa muestra.
- **Coste de DESC en la CPU de Colab** (2 núcleos, 12 GB; las mismas 25 instancias de ResMLP): mediana 12.6 s por
  instancia y ~99 s la primera, frente a 8.6 s y ~101 s en el PC Ryzen; pico de 4.2 GB. Mismos resultados. Colab CPU
  sirve para descargar trabajo del portátil, no para ir más rápido. Falta medir la T4.
- **Preparada una prueba corta en TPU** (aprobada por Miguel): `setup_gpu.sh COMMIT tpu`, validación float64 en la CPU
  del servidor y `scripts/fase2/check_accelerator.py`, que compara pérdida y gradiente con la CPU en float64.
- **Prueba larga de la receta fiel completa** (T4 de 12:10 a ~14:03; 100,000 pasos, 76.5 min, 50 % de mezcla, seed 0).
  En `val-full` (2,755): strict 40.3 % (IC 95 % 36.5–44.3), S 0.654. Objetivos sanos (2,299): strict 29.0 %
  (25.9–32.4), S 0.589; degenerados (456): 97.1 %. Por estrato (todas): tight 5.9 %, medium 24.4 %, loose 91.5 %.
  Ningún acierto sano cruza el plasma. ε se incumple en el 58 % de los casos.
- **`even full` interrumpida en el paso 38,000** al perder la T4: strict 31.8 % y S 0.500 (512 de validación), frente a
  ~37 % y ~0.60 sin `even` a la misma altura.

### Discusiones y hallazgos
- **Cuota:** la T4 volvió a las 12:10, ~19 h después de perderla, y duró menos de 2 h.
- **Receta frente a `direct`:** el IC incluye su envío de 43.9 %, pero no el de 48.7 %. Orientativo: validación frente a
  `test`. Strict casi se estanca desde el paso 58,000 (40.0 %).
- **Colab no concedía T4 desde las ~17:10 del 2026-12-15, ni TPU el 2026-12-16** (3 intentos, 11:01–11:03), pero
  una máquina sin acelerador se crea en 5 s. Apunta a la cuota de aceleradores de la cuenta; la API no lo confirma.
- **El PC Ryzen no sirve para la receta con pérdida física:** 3.4 s por batch de 96 (solo pérdida y gradiente), frente a
  ~0.05 s por paso en la T4; 100,000 pasos serían ~4 días.
- **Corrección.** `stats.paired_comparison` redondeaba a «acierto» el strict promediado entre seeds (contaba cualquier
  instancia acertada por alguna seed). Afectaba solo a la diferencia pareada de strict de la ablation: en los sanos,
  umbrales − Proxima es +0.04 puntos ([−0.05, 0.16]), no +0.09 ([−0.13, 0.35]). S y los porcentajes por modelo estaban
  bien, y D-032 no cambia. Arreglado y con test.
- **Ablation completa, peso 0.1 con 3 seeds** (`val-full`): S 0.071, strict 3.5 %; frente al filtro de Proxima, en los sanos:
  S +0.0002 ([−0.002, 0.003]), strict +0.03 puntos ([−0.06, 0.12]). Sin ventaja, como con 1 seed.
- **Segunda cuenta de Google para Colab: descartada.** El FAQ de Colab prohíbe «using multiple accounts to work around access
  or resource usage restrictions». Se añade Kaggle (una cuenta de Miguel): unas 30 h de GPU por semana y dos T4 por sesión
  según guías de terceros, por confirmar en su cuenta. `scripts/kaggle/` probado solo con una máquina simulada.

- **Receta, 3 seeds por versión** (Kaggle T4 ×2, ~75 min por seed; `val-full`, 2,755). Fiel: strict 40.9 ± 1.2 %, S 0.655
  ± 0.012, sanos 29.7 ± 1.6 %. D-026/D-027: 42.1 ± 1.1 %, 0.668 ± 0.012, sanos 31.1 ± 1.4 %. Diferencia en strict +1.3 puntos,
  IC 95 % [−0.5, 3.0] con seeds y fronteras remuestreadas (3 seeds: intervalo optimista): **no demostrada**. Incumplimientos de
  d_CC 17.8 % → 13.8 % ([−7.3, −0.8] puntos), el indicio más firme. ε se incumple igual (57 %).
- **Control del MLP.** Con el bucle de upstream (3 seeds, cortado a los 30 min) S = 0.080, 0.076, 0.073; con el nuestro (6 seeds)
  0.056–0.064. No se solapan. Hipótesis: el original se quedó en los pasos 32,000–48,000 y el nuestro en 84,000–305,000, y S cae
  al seguir bajando el MSE. En 600 instancias y 2 seeds nuestras, S media 0.091 hacia el paso 45,000 y 0.079 en el 100,000. Se comprueba
  con 6 seeds nuestras paradas en el paso 55,000 (`supervised.stop_at`).
- **Uso del split `test` n.º 1 (2026-12-16), lista fijada antes de ver resultados:** 18 checkpoints con métricas propias:
  MLP, MLP con el bucle de upstream, ResMLP, PerCoilMLP (variable), receta fiel y receta D-026/D-027, 3 seeds cada uno. Decide las
  puertas P2 y P3; no se usa para elegir modelos. Huellas SHA-256 en `outputs/kaggle/checkpoints.sha256` (local).

- **Resultados en `test` (uso n.º 1; media ± desviación de 3 seeds). Puertas P2 y P3 superadas.**

  | Modelo (instancias) | S | Strict | Strict en sanos | Paper / público |
  |---|---|---|---|---|
  | ResMLP (2,771) | 0.075 ± 0.005 | 3.7 ± 0.1 % | 0.04 % | 0.076 ± 0.017; 3.8 ± 0.6 % |
  | MLP (2,771) | 0.063 ± 0.006 | 2.3 ± 0.1 % | 0.04 % | 0.067 ± 0.002; 2.6 ± 0.4 % |
  | MLP, bucle de upstream (2,771) | 0.080 ± 0.004 | 2.5 ± 0.0 % | 0.26 % | igual que el MLP |
  | PerCoilMLP, variable (8,058) | 0.075 ± 0.005 | 2.3 ± 0.1 % | 0.12 % | 0.082 ± 0.005; 2.5 ± 0.1 % |
  | Receta fiel (2,771) | 0.670 ± 0.016 | 44.0 ± 2.0 % | 31.7 % | `direct`: 43.9 y 48.7 % |
  | Receta D-026/D-027 (2,771) | 0.687 ± 0.009 | 44.4 ± 0.7 % | 32.3 % | `direct`: 43.9 y 48.7 % |

  - **P2:** ResMLP (fixed) y PerCoilMLP (variable) quedan dentro de ±2σ en S y strict. El MLP roza el límite en S
    (−0.0041 frente a 2σ = 0.004).
  - **P3:** IC 95 % de strict [40.3, 47.8] (fiel) y [40.8, 48.4] (D-026/D-027). Emparejada por instancia, la fiel
    empata con el envío `288071c` (+0.1 puntos, [−1.9, 2.3]) y queda por debajo del mejor puro, `083eae4` (−4.7, [−7.0, −2.2]).
- **D-026/D-027 sin ventaja demostrada.** En `test`: strict +0.5 puntos [−1.7, 2.5], S +0.017 [−0.002, 0.034] (seeds y fronteras
  remuestreadas). La mejora en d_CC vista en validación no se confirma: −3.2 puntos [−7.8, 2.1]; una seed fiel ya tiene 12 %.
- **MLP, duda cerrada en parte.** Nuestras 6 seeds paradas en el paso 55,000 dan S 0.069 ± 0.009, frente a 0.059 ± 0.003 con el
  entrenamiento completo (pareado p = 0.03) y 0.076 ± 0.003 con el bucle de upstream (p = 0.11). Entrenar más baja S aunque
  baje el MSE. El resto de la diferencia es compatible con el azar, pero no se descarta otra causa.
- **ONNX:** ResMLP, MLP, PerCoilMLP y una seed de cada receta exportados; contrato válido y error relativo ≤ 2.5e−6 en 300
  instancias de validación. Recetas: 28 MiB y 1.7 ms por instancia en el PC Ryzen.

- **DESC confirma las recetas** (`dev-300`, fiel seed 0 y D-026/D-027 seed 1, CPU de Kaggle): 600 de 600 decisiones strict iguales
  a las nuestras, con 208 aciertos; |ΔS| ≤ 1.3e−5. **DESC en la T4: mediana 0.76 s por instancia** (64 s la primera), unas 11
  veces más rápido que el PC Ryzen y con las mismas notas (25 instancias). `val-full` con DESC costaría ~35 min.
- **Revisión crítica en frío** (subagente Opus, recalculó las cifras con código propio): sin fugas de datos ni errores en las tablas.
  Corregido en el informe: conclusiones sin prueba («entrenar más no bastará»), el resultado del MLP original que faltaba y el MLP fuera
  de ±2σ en S. Las configs de la receta no incluían las opciones usadas (50 % de mezcla, 100,000 pasos); ahora sí.
- **Corrección a D-032.** La bajada de cruces con el plasma (12.2 → 3.6 %) ocurre solo en objetivos degenerados; en los sanos es
  1.6 → 1.6 %. Queda como motivo que no se aprecia perjuicio en los sanos. La decisión ya era provisional (Fase 5).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-033 | **Se abandona `even full` y se entrenan 3 seeds por versión** (fiel y D-026/D-027) con 100,000 pasos y 50 % de mezcla. La prueba larga cuenta como seed 0 de la fiel; faltan 5. Decisión de Miguel. | `even full` iba por detrás a igual número de pasos y la cuota de T4 es escasa. | Terminar antes `even full`; más pasos con una sola versión. |

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal); subagente Opus para la revisión crítica.

---

## Entrada 17 — 2026-12-18 — Cierre de la Fase 2 (M2) e informe técnico de `coilgen.physics`

**Fecha:** 2026-12-18
**Sesión / Fase:** sesión 6 (sesión principal en el PC Ryzen); cierre de la Fase 2
**Commits:**

| Hash | Mensaje |
|---|---|
| `170f450` | docs: technical report on coilgen.physics (LaTeX source) |
| `9878ae6` | docs: close phase 2 (milestone M2), coilgen.physics report PDF, roadmap v2.1, journal entry 17 |
| `f2b1217` | Merge branch 'feat/fase2': phase 2 (baselines, evaluator, pure recipe), `--no-ff`. CI de GitHub verde (tests y lint, run 50233633616); tag anotado `v0.2.0` sobre este commit |
| (este) | docs: journal entry 17 with the final hashes and the CI result |

### Qué se hizo
- Claude resumió a Miguel la fase y el informe; Miguel preguntó qué es el evaluador propio, por qué DESC no sirve
  para entrenar y qué toca en la Fase 3.
- **Informe técnico `docs/reports/02b_coilgen_physics.{tex,pdf}`** (14 páginas, en LaTeX a petición de Miguel):
  la física y las matemáticas de las cuatro métricas (frontera, normal, radio menor por el teorema de Green,
  curvas de Fourier, simetrías y signo de la corriente, Biot–Savart con la regla del trapecio, el producto de
  matrices y el giro de los puntos, la nota S), el modo de entrenamiento (penalizaciones con margen, D-026,
  D-027, gradiente escrito a mano), la programación (bloques, `jax.checkpoint`, cotas numéricas), la
  verificación (14 tests, paridad con DESC, velocidad) y lo pendiente para la Fase 4.
- **Tectonic 0.17.0** instalado en `~/.local/bin` (solo PC Ryzen; sin sudo, con permiso de Miguel) para
  compilar LaTeX. Se quita borrando el ejecutable.
- Corregido el docstring de `tests/physics/test_physics.py`, que citaba un `test_parity.py` inexistente: la
  paridad la mide `scripts/fase2/physics_parity.py`.
- **Fase 2 cerrada por decisión de Miguel.** Puertas P1–P3 superadas y Definition of Done cumplida (el
  envío al leaderboard sustituido por la comparación con notas publicadas, D-030). Hito M2 cumplido
  (fecha tentativa 2027-01-11) y marcado con el tag `v0.2.0`. ROADMAP v2.1.
- **Quedan diferidos**, sin bloquear nada: tests de Feynman de Miguel, envío al leaderboard (D-030),
  sincronizar W&B (`wandb login`), receta en `variable_shape` (Fase 5), protección de la pérdida contra
  corrientes nulas o bobinas colapsadas, y el fallo de `desc_runner.done_keys` con una última línea a medias.
- El dataset privado de Kaggle `pochitooo/coilgen-phase2-checkpoints` sigue existiendo; Miguel puede borrarlo
  si no lo necesita (los checkpoints están también en `outputs/kaggle/`, solo en local).

### Notas de traspaso
- Siguiente por orden: **Fase 3** (revisión de literatura), en paralelo con lo que queda de la Fase 4.
  Claude recomienda hacerla antes de la Fase 5, porque la Fase 2 dejó claro que el problema es el error de
  campo y la literatura debe decir qué ideas lo atacan mejor. Pendiente de que Miguel lo confirme.
- Leer: ROADMAP §4 Fases 3–5; Entradas 14–17; `02_fase2_informe.pdf` §8; `02b_coilgen_physics.pdf`.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 18 — 2026-12-18 — Fase 3: literatura, técnicas nuevas, diagnósticos y cartera de la Fase 5

**Sesión / Fase:** sesión 7 (PC Ryzen); Fase 3 completa, rama `feat/fase3`. **Pendiente de que Miguel lea el informe** para fusionar y cerrar M3.

### Commits
| Hash | Descripción |
|---|---|
| `8aba4e1` | docs(literature): phase 3 briefing, note template and citation checker |
| `6c7b262` | docs: reading criteria of the phase 3 diagnostics, fixed before running them |
| `287fe6b` | feat(analysis): phase 3 diagnostics of field error, conflicts and ideal correctors |
| `53c2d7a` | docs(literature): notes on coils, amortisation, generative models, operators and modular nets |
| `8a88574` | docs(literature): notes on fusion ML and open exploration; the recipe has no weight decay |
| `13236e2` | docs(literature): notes on geometry and symmetries; merged, verified bibliography |
| `0b81990` | docs: phase 3 decisions in the roadmap and project guide; notes corrected after the cold review |
| `777f73b` | wip: phase 3 report, synthesis and journal entry 18 (E4 averages and E7 pending) |
| (este) | docs: phase 3 report (PDF), final diagnostics and journal entry 18 |

### Qué se hizo
- Miguel aprobó el plan: fase completa, sin Fable, literatura más diagnósticos sin entrenar, puro primero, y su documento de propuestas solo en local.
- **58 fichas en 8 bloques** con 8 subagentes (5 Opus, 3 Sonnet): los 6 del ROADMAP, más FNO y módulos especializados (ideas de Miguel) y exploración abierta. 156 referencias comprobadas contra arXiv y Crossref.
- **Diagnósticos E1–E7** sobre los checkpoints de la Fase 2, en CPU y sin usar `test`. Criterios de E1–E6 fijados antes; E7 lo pidió el revisor.
- **Revisión en frío** (Opus): reprodujo las cifras y obligó a corregir la interpretación (lista en el informe, §9).
- Entregables: `docs/reports/03_fase3_informe.{md,pdf}`, `03_literature_review.md`, `03_diagnosticos_criterios.md`, `docs/literature/`, `scripts/fase3/`. ROADMAP v2.2.

### Hallazgos
- **E6:** strict sano 66.2 % en filas de entrenamiento, 31.7 % en validación (`tight`: 48.8 y 7.8 %). **E7:** en mezclas nuevas, 30.0 %. La red resuelve lo que ve repetido. Falta saber si las mezclas tienen solución (X0a).
- **θ al revés** en el 35 % de las fronteras de entrenamiento: misma superficie, otros coeficientes. El 24 % de las mezclas de la receta se cruza; 6 % tras unificar.
- **E3:** conflicto en los pesos entre campo y d_CP (coseno −0.19; criterio cumplido, medida ruidosa). **E2:** mejorar d_CP un 5 % empeora ε más de un 5 % en 1 de cada 4 casos.
- **E5 (24 fallos, correctores ideales):** strict 58 % conjunto, 25 % espacio nulo, 21 % libre; S 0.98, 0.91, 0.45. No cumple el criterio en strict.
- **E4:** mejor de 6 por oráculo, +5.4 puntos: G4 no superada. Promediar 3 seeds, +0.9 puntos (no significativo); las 6, −3.6.
- **E1:** el 65 % de la energía del error está en modos ≤ 4, pero anularlos deja ε en 1.26 veces el objetivo.
- ConStellaration tiene 75,514 fronteras con N_FP = 3 sin usar (20,374 con los filtros del paper). Ninguna regla lo prohíbe ni lo autoriza.

### Incidencias
- El límite de uso cortó la sesión dos veces y el cierre de la sesión, otra: todo era reanudable y no se perdió nada.
- E3 ocupaba ~4 GB y Claude Code paró la cadena por falta de memoria; reescrito por filas (2.6 GB).
- Un trozo de E5 calculado con otro tamaño de muestra se borró y recalculó: no mezclar valores de `--n` en una carpeta.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-034 | Sin Fable: Opus es el modelo más fuerte. Decisión de Miguel | Indicación al aprobar la fase | – |
| D-035 | **Retirada el 2026-12-19 sin haberse aprobado (ver Entrada 19).** Proponía: A4 (plasmas nuevos) primero, con X0 y θ unificado por delante; A5 aplazada por coste; FNO y módulos en la oleada 3 con las mismas reglas | E3–E7 y la literatura | Empezar por A5 (D-022); poner una puerta previa solo a los módulos |

### Notas de traspaso
- Miguel: leer `03_fase3_informe.pdf`, confirmar D-035 y decidir si se pregunta a Proxima por las fronteras externas. Papers ancla y test de Feynman, diferidos.
- Siguiente: Fase 5, oleadas 0 y 1 (`03_literature_review.md` §5). X0a va primero porque decide si se adelanta la oleada 4.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal, 5 subagentes de literatura y el revisor); Sonnet 5.5 (3 subagentes).

---

## Entrada 19 — 2026-12-19 — Fase 3: D-035 retirada, catálogo de arquitecturas y auditoría de los datos oficiales

**Sesión / Fase:** sesión 8 (PC Ryzen); Fase 3, rama `feat/fase3`. **Pendiente de que Miguel revise** para cerrar M3 y fusionar.

### Commits
| Hash | Descripción |
|---|---|
| (este) | feat: architecture catalogue with runnable skeletons, data audit and phase 5 as a comparison |

### Qué se hizo
- Miguel leyó el informe y no aprobó D-035. Criticó, con razón, que la receta de la Fase 2 se entrenara con fronteras mezcladas cuya física nunca se comprobó, y que el informe no incluyera la lista de arquitecturas.
- **Catálogo** (`docs/reports/03b_catalogo_arquitecturas.{md,pdf}`): 17 fichas con diagrama, flujo de información, ventajas, desventajas y veredicto. La FNO va en dos versiones: pura y con Biot–Savart.
- **Esqueletos ejecutables** (`src/coilgen/models/catalog.py`, `tests/test_catalog.py`): 18 redes sin entrenar, misma entrada, misma salida y 7.1–7.5 M de parámetros. Los diagramas leen los tamaños de ahí.
- **Bloque L9** de literatura: VAE, GAN, flujos normalizantes, grafos, KAN y Mamba. 13 referencias nuevas; 169 en total, comprobadas.
- **Fase 5 rehecha** en el ROADMAP (v2.3), el informe y la síntesis.
- **Auditoría física** de los datos oficiales de entrenamiento (`scripts/fase3/official_data_audit.py`).

### Hallazgos
- **Las referencias degeneradas casi siempre atraviesan el plasma** (la Fase 2 ya lo vio en el 43 % de las `loose`; aquí se mide en las filas de entrenamiento)**:** 27 de 31 revisadas, frente a 0 de 169 sanas. Son el 17 % de las filas de entrenamiento (8,520) y 903 fronteras no tienen otra.
- 21 fronteras oficiales tienen una punta que se cruza a sí misma (97 filas, 3 sanas). Los objetivos recalculados coinciden con los del dataset (error máximo 4 × 10⁻⁵).
- **θ:** en `fixed_shape`, el signo de `z_sin[1,0]` y el del área coinciden en todas las fronteras. En `variable_shape` discrepan en el 0.9 %: allí hay que usar el área. Comprobado en 24 casos que invertirlo deja iguales κ, d_CC y ε (≤ 10⁻¹³) y la pérdida de entrenamiento; d_CP cambia hasta un 0.06 % por la malla de medida (0.002 % con una malla 7 veces más fina).
- Transolver hace 840 veces más multiplicaciones que la ResMLP con los mismos parámetros.

### Incidencias
- El portátil se suspendió una hora con la auditoría en marcha. Con `systemd-inhibit` y `kde-inhibit --power` no volvió a ocurrir durante la sesión.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-035 | Retirada | Miguel no la aprobó: se apoyaba en datos externos y aplazaba la comparación de redes | – |
| D-036 | La Fase 5 es una comparación de arquitecturas, solo con datos oficiales y sin mezclas. Decisión de Miguel; el detalle (brazos, etapas y criterios) está pendiente de su revisión | Quiere saber qué red es mejor aunque cueste más GPU | D-035 |
| D-037 | Normas de datos de Miguel: la física correcta es lo primero, y ningún dato inventado o transformado se usa sin comprobarla; por ahora, solo el dataset oficial | Las mezclas de la Fase 2 nunca se comprobaron | – |

### Notas de traspaso
- **Decisiones pendientes de Miguel:** (1) qué hacer con las filas degeneradas; (2) aprobar cómo se unifica θ (explicado en la sesión, **sin implementar**); (3) revisar la lista de redes; (4) cerrar la fase.
- El catálogo y el plan nuevo no han pasado por un revisor en frío.
- Las cifras de la receta de la Fase 2 (32.3 % en sanos de test) son **con mezclas y con filas degeneradas**. La Fase 5 empieza por reentrenar el control.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal, sin subagentes).

---

## Entrada 20 — 2026-12-21 — Conteo completo de los datos oficiales de entrenamiento

**Sesión / Fase:** sesión 9 (PC Ryzen); Fase 3, rama `feat/fase3`.

### Commits
| Hash | Descripción |
|---|---|
| (este) | feat(analysis): count every official training row for degenerate targets, coils inside the plasma and self-crossing tips |

### Qué se hizo
- Miguel pidió cifras totales, no muestras. `scripts/fase3/count_training_data.py` revisa **todas** las filas de nuestros train y validación, en las dos pistas. Es reanudable y por bloques, porque el primer intento se quedó sin memoria y otro se cortó al reiniciarse el portátil.

### Hallazgos
| | fixed train | fixed val | variable train | variable val |
|---|---|---|---|---|
| Filas / fronteras | 50,451 / 5,808 | 2,755 / 306 | 147,742 / 13,036 | 8,108 / 689 |
| Degeneradas | 8,520 | 456 | 21,050 | 1,121 |
| Bobinas de referencia dentro del plasma | 7,977 (99 sanas) | 430 (6 sanas) | 19,553 (233 sanas) | 1,042 (16 sanas) |
| Filas de fronteras con punta | 97 (3 sanas) | 5 | 278 (13 sanas) | 5 |
| Quedan sin los tres grupos | 41,829 / 4,902 | 2,293 / 257 | 126,446 / 11,712 | 6,971 / 628 |

- Casi todo ocurre en `loose`; en `tight` no hay ni degeneradas ni cruces.
- La muestra de la Entrada 19 decía 0 de 169 sanas con cruce. El conteo completo encuentra 99 en fixed (0.2 % de las sanas).

### Decisiones
Ninguna nueva. Miguel está de acuerdo en no enseñar a la red con las filas degeneradas ni con las fronteras con punta, pero confirmará tras ver las cifras.

### Notas de traspaso
- Falta que Miguel confirme qué filas se usan y apruebe el reentrenamiento del control en Kaggle.
- θ: aprobado para el inicio de la Fase 5 (Miguel, 2026-12-20), todavía sin implementar.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 21 — 2026-12-22 — `variable_shape` y datos físicamente correctos para la Fase 5; documento de datos y catálogo v2

**Sesión / Fase:** sesión 9 (PC Ryzen); Fase 3, rama `feat/fase3`.

### Commits
| Hash | Descripción |
|---|---|
| (este) | feat: phase 5 on variable_shape with physically sound rows only; training-data reference and variable-coil catalogue |

### Qué se hizo
- Miguel preguntó cuándo se había decidido trabajar solo con `fixed_shape`. **Nunca lo decidió.** Fue una propuesta de Claude en la Fase 3, presentada en los documentos como si estuviera decidida. Los ejemplos de `fixed_shape` están todos dentro de `variable_shape` (53,206 de 155,850 oficiales).
- **Decisiones de Miguel:** D-038 y D-039 (abajo).
- `scripts/fase3/count_training_data.py` ampliado: desglose por celda (N_FP, N_C), estrato, criterio de degeneración, sentido de θ por N_FP, rangos de requisitos y coste relativo. Números en `numbers_training_data.json`.
- **Documento de datos:** `docs/reports/03c_datos_entrenamiento.{md,pdf}`.
- **Catálogo versión 2:** `docs/reports/03b_catalogo_arquitecturas_v2.{md,pdf}`, con esqueletos en `src/coilgen/models/catalog_variable.py` (tests en `tests/test_catalog_variable.py`) y diagramas `v*.png` (`scripts/fase3/architecture_diagrams_variable.py`). Entrada de 94 números (se añaden N_FP y N_C), salida de 8 ranuras × 46 con máscara, posición de cada ranura y atención solo entre bobinas reales. La ficha 1 añade la variante por bobina. La versión 1 se conserva, marcada como superada para la Fase 5.
- Actualizados ROADMAP (v2.4), `03_literature_review.md` §3 y §5, el informe de la Fase 3 (§3.4, §8.2) y `CLAUDE.md`.

### Hallazgos
- Con la mezcla real de máquinas y batches de una sola celda, el cálculo físico por paso cuesta 1.19 veces el de `fixed_shape`. Mezclar celdas en un batch obligaría a rellenar hasta la mayor, más de 4 veces el coste.
- Los 19 esqueletos v2 quedan a ±2.5 % de los 7.34 M de la red actual. Con tres máquinas distintas (3,5; 2,8; 5,4), las ranuras sobrantes salen exactamente a cero.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-038 | La comparación de arquitecturas de la Fase 5 se entrena con **`variable_shape`** desde el principio. Solo la red de control (ResMLP) se entrena además únicamente con `fixed_shape`, para medir cuánto aportan las demás celdas | No gastar el doble de cómputo; usar todos los datos oficiales; el límite medido es la generalización | `fixed_shape` primero y `variable_shape` después (propuesta de Claude, nunca aprobada) |
| D-039 | Solo se entrena con ejemplos **físicamente correctos**: sin degenerados, sin bobinas de referencia dentro del plasma y sin plasmas con punta (126,446 de 147,742 en `variable_shape`) | No enseñar mala física a la red (D-037) | Conservarlos solo con pérdida física (opción C) |

D-036 sigue en pie (comparación de arquitecturas), ahora con D-038 y D-039. θ: aprobado por Miguel el 2026-12-20 para la etapa 0.

### Notas de traspaso
- Siguiente: etapa 0 de la Fase 5. Implementar filtro, θ, batches por celda y salida con máscara en entrenamiento, evaluación y ONNX, con tests. Después, el control de dos maneras en Kaggle (~6.5–7 unidades).
- Miguel aún no ha cerrado la Fase 3 ni autorizado el merge a `main`.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 22 — 2026-12-22 — Revisión independiente del catálogo v2, los datos y el plan; correcciones

**Sesión / Fase:** sesión 9 (PC Ryzen); Fase 3, rama `feat/fase3`.

### Commits
| Hash | Descripción |
|---|---|
| (este) | fix: findings of the independent review (coupling-flow leak, finer tip check, encircling check, phase 5 costs and controls) |

### Qué se hizo
- A petición de Miguel, un subagente Opus con esfuerzo alto revisó en frío, sin modificar el repositorio, el catálogo v2, el documento de datos, el plan de la Fase 5 y la coherencia de D-038 y D-039. Su veredicto: se puede cerrar con correcciones; **ningún fallo crítico**, seis importantes y 16 menores. Todos corregidos.
- **I1.** Ficha 14 (flujo normalizante): el ruido de las ranuras vacías influía en las reales y la máscara final rompía la reversibilidad. Corregido en `catalog_variable.py`: ruido enmascarado y escala y desplazamiento a cero en las ranuras vacías. Test nuevo en las 19 redes (`test_empty_slots_never_reach_the_real_coils`); comprobado que falla con la versión antigua.
- **I2.** Ficha 6: la física se calcula para las 4 propuestas, así que cuesta 4–5 unidades.
- **I3.** La final usa 3 seeds nuevas por finalista; la seed de la criba no cuenta.
- **I4.** El control de dos maneras mide la aportación de las otras celdas a igual cómputo; la red de `fixed_shape` no se evalúa fuera de su celda.
- **I5.** Puntas: 97 cortes de medio periodo, cruce de segmentos con 256 puntos y número de vueltas de la tangente (2,048 puntos). Nuevas cifras en `03c`.
- **I6.** Cuarta comprobación: una bobina modular gira una vez alrededor de una curva interior del plasma (la parte m = 0, o el centro de cada sección si aquella se sale). Algunas bobinas de referencia son lazos al lado del plasma («de silla»).
- Plan de la Fase 5 revisado: 44–61 unidades, 55–76 h de T4.

### Hallazgos (conteo completo, nuestro train)
| | `variable_shape` | `fixed_shape` |
|---|---|---|
| Plasmas con punta (antes) | 70 (39) | 38 (21) |
| Filas de esos plasmas (sanas) | 490 (25) | 173 (7) |
| Filas correctas con D-039 | 126,434 de 11,704 plasmas | 41,825 de 4,900 |
| … con alguna bobina que no rodea el plasma | 1,257 (1.0 %; `tight` 68, `medium` 546, `loose` 643) | 345 |
| Correctas si también se quitan | 125,177 | 41,480 |
| Plasmas sin curva interior válida (filas sin comprobar) | 8 (87) | 8 (37) |

En validación de `variable_shape`, 90 de las 6,971 filas correctas tienen una de esas bobinas.

### Decisiones
Ninguna nueva en esta entrada. Miguel decidió después quitar también esas filas (D-040, Entrada 23).

### Notas de traspaso
- Tras esa decisión: fusión de `feat/fase3` en `main`, CI y cierre de M3. Miguel lo autorizó si la revisión salía correcta.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal); Opus (subagente revisor, esfuerzo alto).

## Entrada 23 — 2026-12-22 — D-040 (bobinas «de silla») y cierre de la Fase 3 (M3)

**Sesión / Fase:** sesión 9 (PC Ryzen); Fase 3, rama `feat/fase3`, fusionada en `main`.

### Commits
| Hash | Descripción |
|---|---|
| `c438b06` | feat: drop reference coils that do not encircle the plasma (D-040) and close phase 3 |
| `91585fc` | Merge branch 'feat/fase3': phase 3 (literature, diagnostics, architecture catalogue, training data) — CI de GitHub en verde |
| (este) | docs: journal entry 23 with the final hashes and the CI result |

### Qué se hizo
- **Decisión de Miguel (D-040):** también se quitan las filas con alguna bobina de referencia que no rodea el plasma, y las de los 8 plasmas donde no se pudo comprobar. Pidió una explicación más detallada de qué es una bobina «de silla» y que quede en el documento de datos.
- `count_training_data.py`: `coil_windings` (vueltas de cada bobina alrededor de una curva interior del plasma) y la máscara final de entrenamiento (`training_rows`), que pasa las cuatro comprobaciones. Conteo completo repetido.
- `saddle_coil_figure.py` (nuevo): mide estas bobinas y dibuja dos ejemplos reales (`figures/fase3/datos_bobina_silla.png`, `numbers_saddle_coils.json`). La búsqueda de puntas, lenta, se hace solo en los plasmas candidatos.
- `03c` §4.4 reescrita: qué es una bobina modular y una de silla, cómo se mide, los dos tipos, por qué no es física incorrecta y por qué se quitan. Cifras actualizadas en `03c`, el informe, el catálogo v2, la revisión de literatura, el ROADMAP (v2.5) y `CLAUDE.md`.
- **Cierre de la Fase 3 (M3)**, con la autorización de Miguel: fusión de `feat/fase3` en `main` (`--no-ff`, `91585fc`); CI de GitHub en verde. Tests locales: 159 pasan, 1 omitido. Sin etiqueta de versión: el ROADMAP no prevé una para M3.

### Hallazgos
| Entre las filas que pasan las otras tres comprobaciones (`variable_shape`) | Filas | Longitud frente a las otras bobinas | Error de campo (mediana) |
|---|---|---|---|
| Lazo corto, al lado del plasma | 694 | ~0.5–0.9 | 4.1 % |
| Lazo largo, un rodeo lejos del plasma | 563 | ~3–4 | 27.5 % |
| Resto (las que se usan) | 125,125 | | 3.3 % |

- Casi todas dan cero vueltas alrededor del plasma; llevan una corriente normal.
- Pasar de una bobina que rodea el plasma a una que no lo rodea obliga a cortarlo: una red que aprenda las dos formas producirá bobinas que cruzan el plasma entre medias.

| Datos de entrenamiento finales (D-039 + D-040) | `variable_shape` | `fixed_shape` |
|---|---|---|
| Nuestro train | **125,125** filas de 11,620 plasmas | **41,464** de 4,859 |
| Nuestra validación | 6,881 de 621 | 2,267 de 254 |

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-040 | No se entrena con filas en las que alguna bobina de referencia no rodea el plasma (bobinas «de silla»), ni con las de los 8 plasmas donde no se puede comprobar | Es otra forma de solución, un 1 % de los datos, con un error de campo tres veces mayor; mezclarla con los aros enseña a la red bobinas que cruzan el plasma | Conservarlas: son filamentos válidos que cumplen sus requisitos |

### Notas de traspaso
- **Fase activa: Fase 5**, etapa 0: filtro de datos (D-039, D-040), unificación de θ, batches de una sola celda y salida de 8 ranuras con máscara en entrenamiento, evaluación y ONNX, con sus tests. Después, el control de dos maneras en Kaggle (unas 8 h de T4), cuando Miguel lo confirme.
- Diferido para Miguel, sin bloquear: los 5 papers ancla y el test de Feynman de la Fase 3.
- `count_training_data.py` tardó ~2.5 h en CPU por la búsqueda fina de puntas (compara cada tramo de cada sección con todos los demás, en un solo núcleo). Desde ahora esa búsqueda también se guarda en `outputs/fase3/count/`, como la de bobinas dentro del plasma; el archivo se crea en la próxima ejecución.

### Modelo(s) de Claude usados
- Opus 5.5 (sesión principal).

---

## Entrada 24 — 2026-12-22 — `CLAUDE.md` nuevo y más corto; documentos de benchmark y de cómputo

**Sesión / Fase:** sesión 10 (PC Ryzen); mantenimiento, antes de empezar la Fase 5.

### Commits
| Hash | Descripción |
|---|---|
| `0a41599` | docs: journal entry 23 with the final hashes and the CI result (commit de la bitácora de la Entrada 23) |
| (este) | docs: shorter CLAUDE.md; benchmark and compute references; single PC |

### Qué se hizo
- **`CLAUDE.md` reescrito** a petición de Miguel, con la estructura que aprobó: proyecto, reglas, reto, datos, hallazgos, comandos, trampas, convenciones y dónde buscar. Baja de 27 a 12 KB.
- **`docs/BENCHMARK.md`** (nuevo): contrato ONNX, baselines, warm-start, leaderboard, módulos de upstream y limitaciones.
- **`docs/COMPUTE.md`** (nuevo, previsto desde la Fase 0): este PC, Kaggle, Colab y universidad. Lo del cluster sigue pendiente de tener acceso.
- ROADMAP (v2.6) y `COLAB.md` sin el PC Celeron; `COLAB.md` y `src/coilgen/export/onnx.py` ya no remiten a secciones del `CLAUDE.md` antiguo.
- Las cifras se comprobaron con el paper, el código de upstream y nuestros `numbers_*.json`.

### Hallazgos
- El `CLAUDE.md` antiguo decía que la superficie se evalúa en 161 × 161 puntos. Eso vale solo para d_CP; el error de campo usa 81 × 161.
- `03_literature_review.md` §5 conserva cifras anteriores a D-040 (6,971 filas de validación y la cuarta comprobación «pendiente»). Miguel decidió dejarlo así: para los datos manda `03c_datos_entrenamiento.md` (6,881).

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-041 | Se trabaja en un solo PC, el Ryzen. Sustituye a D-013 en lo de los dos PCs y su sincronización | Miguel ya no usa el Celeron | Mantener la información de los dos |
| D-042 | `CLAUDE.md` lleva solo lo que importa en cada sesión; el detalle va en documentos por tema, el estado en el ROADMAP y la historia aquí. Máximo 10 hallazgos | Se carga entero en cada sesión y las reglas quedaban escondidas entre cifras | Pasarlo todo a la bitácora: es cronológica y cuesta buscar en ella |

### Notas de traspaso
- La fase activa sigue siendo la 5, etapa 0 (Entrada 23).

### Modelo(s) de Claude usados
- Opus 5.6 (sesión principal).

---

## Entrada 25 — 2026-12-22 — LÁMINA: arquitectura nueva que junta FNO y módulos especializados

**Sesión / Fase:** sesión 11 (PC Ryzen y T4 de Colab); diseño para la Fase 5, rama `feat/fase5-lamina`.

### Commits
| Hash | Descripción |
|---|---|
| `3491736` | docs: shorter CLAUDE.md; benchmark and compute references; single PC (commit de la bitácora de la Entrada 24) |
| `c82d033` | feat(models): LAMINA, Fourier operators with specialised modules, with its evidence and pilot |
| (este) | docs: LAMINA report, animation and references; LAMINA-P enters phase 5 (D-043) |

### Qué se hizo
- **Idea de Miguel:** juntar las FNO y los módulos especializados del catálogo en una sola arquitectura, con una versión pura y otra que pueda usar física y nada más.
- **Diseño, LÁMINA.** La red predice una lámina de corriente continua alrededor del plasma, cuatro módulos la corrigen y se corta en N_C bobinas. Cada módulo es un tipo distinto de operador de Fourier, según la física de su requisito. Las dos versiones solo se diferencian en el sensor: **LÁMINA-P** (7.37 M pesos) lo aprende; **LÁMINA-F** (7.39 M) lo calcula con una evaluación de Biot–Savart y distancias.
- `src/coilgen/models/lamina.py` y `tests/test_lamina.py` (19 tests).
- `scripts/fase5/`: medidas previas al entrenamiento, piloto, figuras, diagrama y animación.
- Informe `docs/reports/03d_arquitectura_lamina.{md,pdf}` y animación `docs/reports/03d_lamina_animacion.html`, con lo que calculan por dentro las redes del piloto.
- Siete referencias nuevas comprobadas (`docs/literature/L10_lamina/refs.bib`, unidas a `references.bib`).

### Hallazgos
Piloto en una T4: **una seed**, cinco máquinas de 17, 2,500 pasos de imitación y 4,000 con física; 560 casos de nuestra validación, sin degenerados, con la malla oficial. No es `val-full`: estas notas no se comparan con las de la Fase 2.

| Redes puras | S, entrenamiento | S, validación | strict, validación |
|---|---|---|---|
| ResMLP, mismos pasos | 0.54 | 0.33 | 16.6 % |
| ResMLP, mismo tiempo de GPU | 0.76 | 0.39 | 19.3 % |
| LÁMINA-P | 0.66 | 0.45 | 20.5 % |

- Red híbrida, aparte: LÁMINA-F, S 0.80 en entrenamiento, 0.57 en validación y strict 27.5 %.
- P supera en S a la ResMLP con el mismo tiempo (+0.06, de +0.04 a +0.08). **En strict no está demostrado** (+1.3 puntos, de −1.3 a +3.6). Los intervalos no incluyen la seed.
- Con 6 bobinas, que nunca vio, la distancia de P a la referencia sube un 4 %; la de la ResMLP, un 52 % (solo imitación).
- Los módulos se especializan a medias: campo y separación, sí; curvatura casi sobra; **Holgura hace más de la mitad de la corrección y afecta a todo**. Arreglo propuesto, sin probar: que no lea el tronco.
- Un paso con física cuesta 0.21 s, frente a 0.04 s de la ResMLP: unas 6–9 h de T4 por entrenamiento completo (estimado).

### Incidencias
- LÁMINA-F con batch de 96 no cupo en la memoria de la T4 durante la fase con física. Se usó 64 para todas las redes.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-043 | **LÁMINA-P entra en los entrenamientos de la Fase 5** (primera ronda, con las puras). **LÁMINA-F se deja para después, con las híbridas** (Fase 7), siempre en tabla aparte | Decisión de Miguel. P es pura (D-024) y en el piloto generaliza mejor que la ResMLP; F evalúa Biot–Savart, y la línea principal es la pura (D-018) | Entrenar también F en la Fase 5, en la tabla de híbridas |

### Notas de traspaso
- La fase activa sigue siendo la 5, etapa 0. La interfaz común debe incluir LÁMINA-P.
- P suma unas 7–10 unidades al plan (total: 51–71, 64–89 h de T4) y 15–21 más si llega a la final.
- **Pendiente de Miguel:** qué controles de LÁMINA-P se entrenan (`03d`, §7). El criterio de éxito pide ganar también al control propio de la red. El primero que propongo es «sin módulos».
- Antes de la primera ronda: comprobar si P cabe con batch de 96, el del protocolo, y probar la exportación a ONNX, que está sin hacer.
- La FNO con Biot–Savart (ficha 3) sigue en la Fase 5, como estaba.
- Los checkpoints del piloto están solo en este PC (`outputs/colab/out/`), fuera de git.

### Modelo(s) de Claude usados
- Opus 5.6 (sesión principal).

---

## Entrada 26 — 2026-12-22 — Fusión de LÁMINA en `main` y arreglo de la CI

**Sesión / Fase:** sesión 11 (PC Ryzen); diseño para la Fase 5, rama `feat/fase5-lamina`.

### Commits
| Hash | Descripción |
|---|---|
| `f5f999c` | docs: LAMINA report, animation and references; LAMINA-P enters phase 5 (D-043) (commit de la bitácora de la Entrada 25) |
| `9ea1302` | Merge branch 'feat/fase5-lamina': LAMINA, Fourier operators with specialised modules (D-043) — **CI en rojo** |
| (este) | fix(models): LAMINA-F runs when float64 is on |

### Qué se hizo
- Fusión de `feat/fase5-lamina` en `main` (`--no-ff`), con la autorización de Miguel. La CI de GitHub falló en nuestros tests.
- **Arreglo** en `exact_errors` (`src/coilgen/models/lamina.py`): las bobinas pasan al mismo tipo de número que la entrada antes de calcular el campo. Con 32 bits, como en el piloto, no cambia nada.
- Dos tests nuevos (21 en total): las dos redes con los 64 bits activados. Los demás tests de LÁMINA fijan ahora 32 bits, para no depender del orden.

### Incidencias
- **Causa:** importar DESC activa los números de 64 bits en todo el proceso. En la CI, `test_curves.py` lo importa justo antes de los tests de LÁMINA, y LÁMINA-F mezclaba 32 y 64 bits. LÁMINA-P no fallaba.
- **Por qué no se vio aquí:** antes del commit, los tests de LÁMINA se pasaron en un proceso aparte, por la memoria de este PC.

### Decisiones
Ninguna.

### Notas de traspaso
- Al repartir los tests en procesos, pasar también `tests/test_curves.py tests/test_lamina.py` juntos: es el orden que rompió la CI.
- Los tests de LÁMINA gastan 2–3.6 GB por proceso: dos procesos a la vez como mucho en este PC.

### Modelo(s) de Claude usados
- Opus 5.6 (sesión principal).

---

## Entrada 27 — 2026-12-23 — Fase 4: mallas, márgenes y protección de la pérdida física

**Sesión / Fase:** sesión 12 (PC Ryzen y T4 de Colab); Fase 4, rama `feat/fase4`.

### Commits
| Hash | Descripción |
|---|---|
| `ce75711` | fix(models): LAMINA-F runs when float64 is on (commit de la bitácora de la Entrada 26) |
| `740d96d` | Merge branch 'feat/fase5-lamina': LAMINA-F runs when float64 is on |
| `6b6ca88` | docs: phase 4 criteria, fixed before measuring |
| `550f9a2` | feat(training): optional meshes, separate coil shifts and a collapse guard in the loss |
| `c6c56d6` | feat(analysis): mesh convergence study of the four metrics |
| `99e071d` | feat(training): common loss of Phase 5, with its speed and harm checks |
| `f64fc47` | feat(training): 80 field points per coil in the common loss of Phase 5 |
| `f618817` | feat(analysis): figures and numbers of the phase 4 study |
| (este) | docs: phase 4 report |

### Qué se hizo
- Sesión de preguntas de Miguel sobre la fase (mallas, D-026, márgenes, colapsos, remates, criterio de velocidad). Las explicaciones están en el informe, §2, §4, §5 y §7, como pidió.
- **Criterios escritos antes de medir** (`04_criterios.md`), con aviso de lo que ya se había visto al planificar.
- **Test de convergencia** con 304 diseños de validación: valor real por zoom, una resolución cada vez y 20 desplazamientos.
- **Punto ciego en d_CC, confirmado y arreglado.** La receta mueve todas las bobinas a la vez y algunos acercamientos no se ven nunca (14 % en el percentil 95, igual tras 10 que tras 320 pasos). De 16 predicciones que incumplen d_CC, la pérdida veía 11 como correctas. Con un desplazamiento propio por bobina no se escapa ninguna.
- **Pérdida común de la Fase 5** en `configs/fase5/loss.yaml`. Las opciones nuevas están apagadas por defecto: un test fija los números de la receta de la Fase 2, y 200 pasos de entrenamiento dan pesos idénticos bit a bit con el código de `740d96d`.
- **Protección contra colapsos**, con vigilancia en cada checkpoint. No toca ninguna de las 132,024 referencias válidas.
- Remates: dos espiras coaxiales, cobertura de `coilgen.physics` (100 %, 185 líneas), tiempo y memoria por lote en la T4.
- **Entrenamiento corto en la T4**, pérdida vieja contra nueva, 3 seeds: ΔS = +0.001 [−0.005, +0.007], Δstrict = −0.4 puntos [−1.4, +0.5], sin pasos con NaN. Ni daño ni mejora.
- **Criterios C0–C7: se cumplen los ocho.** `test` no se ha usado.
- Toda la batería de tests en verde: 52 (física y pérdida), 27 (curvas y LÁMINA), 117 (resto) y 41 (benchmark oficial).
- Informe `04_fase4_informe.{md,pdf}`.

### Decisiones
| ID | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|
| D-044 | El criterio de cierre «≥ 100 veces más rápido que DESC» se cambia por: validación completa de `fixed_shape` (2,755 filas) en menos de 10 min en una T4, con la paridad intacta. Decisión de Miguel | Se escribió antes de medir. Con la malla oficial los dos hacen casi las mismas cuentas, y la velocidad útil la da la malla de entrenamiento | Dejarlo como no cumplido; optimizar el evaluador |
| D-045 | En d_CC, la segunda bobina de cada par lleva su propio desplazamiento al azar. Matiza D-026 | Punto ciego permanente medido; el arreglo no cuesta tiempo | Más puntos: con 96 el error permanente baja, pero no desaparece, y cuesta un 22–48 % más |
| D-046 | Malla de la Fase 5: 80 puntos por bobina para el campo; el resto, como la receta. Las penalizaciones se reescalan para no depender del número de puntos | Cumple C1, C2 y C4. Con 64, el campo no cumple en las referencias solas | 96 puntos (25–29 % más de tiempo); no reescalar, que da el doble de peso al campo con 8 bobinas que con 4 |
| D-047 | Márgenes: d_CC 4 %, d_CP 3 %, curvatura **3 %** (antes 1.5 %), campo 15 %. Regla en geometría: error de malla + 2 %. Aprobados por Miguel, a falta del test, y confirmados por él | La medida da 4, 3 y 2.5 %; el último se queda en el mínimo acordado | Seguir con el 1.5 % de la receta pública |
| D-048 | Protección contra colapsos desde el primer paso: corriente ≥ 0.15 veces la media y longitud ≥ 0.8 · 2πa, y vigilancia en cada checkpoint | Hueco real en la pérdida, aunque no se ha visto ningún caso; añadirla a mitad obligaría a repetir entrenamientos | Solo vigilar |

### Incidencias
- **El primer «valor real» no lo era.** El zoom se quedaba a medio camino cuando dos bobinas van casi paralelas. Se vio porque una malla daba una distancia menor que la «real», algo imposible. Corregido antes del estudio, y ahora hay un test que lo vigila.
- La primera malla propuesta (96 puntos en campo y d_CC) costaba entre un 50 y un 75 % más por paso. Superaba el criterio C4 y se descartó.
- `benchmark.py` falló en la T4 al primer intento por pasar a la red solo filas de 3 periodos.
- **Paridad:** al comparar con las métricas del dataset, una fila de 2,755 se iba a 5.2 × 10⁻⁴ en curvatura. Es el redondeo a float32 de `load_rows` en una bobina muy picuda. En float64 la diferencia máxima es 6 × 10⁻¹¹ (2,741 filas). Queda por debajo de la tolerancia de strict.
- Dos procesos de tests a la vez llenaron la memoria del PC y Claude Code paró tareas en segundo plano. No se perdió nada, pero en este PC los tests pesados van de uno en uno.

### Notas de traspaso
- **Miguel:** leer `04_fase4_informe.pdf`. Después, fusionar `feat/fase4` en `main` y etiquetar `v0.3.0` (cierra M4).
- Aplazado, sin fecha: derivaciones a mano de Miguel (campo de un filamento y curvatura).
- Siguiente: etapa 0 de la Fase 5. Repetir allí la comprobación C3 en `variable_shape` y llevar `train_seed` a varias máquinas.
- Cómputo: una T4 de Colab, entre una y dos horas. Runtime borrado.

### Modelo(s) de Claude usados
- Opus 5.6 (sesión principal).

---

## Entrada 28 — 2026-12-23 — Cierre de la Fase 4 (M4)

**Sesión / Fase:** sesión 12 (PC Ryzen); cierre de la Fase 4, rama `feat/fase4`, fusionada en `main`.

### Commits
| Hash | Descripción |
|---|---|
| `ae9afa5` | docs: phase 4 report (commit de la bitácora de la Entrada 27) |
| `03595dc` | docs: close phase 4 (milestone M4), roadmap v2.9, journal entry 28 |
| `53f71e7` | Merge branch 'feat/fase4': phase 4 (mesh convergence, margins and collapse guard of the physics loss) — CI de GitHub en verde, etiqueta `v0.3.0` |
| (este) | docs: journal entry 28 with the final hashes and the CI result |

### Qué se hizo
- **Miguel leyó el informe de la Fase 4** y autorizó el cierre: fusión en `main`, CI y etiqueta `v0.3.0`.
- Batería completa en **un solo proceso**, como en la CI: 196 pasan, 1 omitido (24 min en este PC). Es la comprobación que faltaba en la Entrada 27, donde los tests se pasaron por partes. Benchmark oficial: 41 pasan.
- ROADMAP v2.9 (M4 cumplido) y estado de `CLAUDE.md`.
- Fusión de `feat/fase4` en `main` (`--no-ff`, `53f71e7`). CI de GitHub en verde a la primera (estilo 9 s, tests 7 min 15 s). Etiqueta `v0.3.0` sobre el commit de fusión.

### Decisiones
Ninguna.

### Notas de traspaso
- **Fase activa: Fase 5**, etapa 0: filtro de datos (D-039, D-040), unificación de θ, batches de una sola celda, salida de 8 ranuras con máscara en entrenamiento, evaluación y ONNX, y `train_seed` con varias máquinas. Todas las redes usan `configs/fase5/loss.yaml`.
- Diferido para Miguel, sin bloquear: derivaciones a mano (campo de un filamento y curvatura) y test de Feynman de la Fase 4.

### Modelo(s) de Claude usados
- Opus 5.6 (sesión principal).
