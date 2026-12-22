# El benchmark CoilStellaration: referencia

Material de consulta sobre el benchmark. La explicación corta del reto está en `CLAUDE.md`, sección 3.
Creado y comprobado el 2026-12-22 contra el paper (arXiv:2611.12689), el código de upstream y el dataset de
resultados públicos.

## 1. Puntuación: detalles

La fórmula está en `CLAUDE.md`. El código oficial es `benchmark/scoring.py`, con los valores de
`ScoringSettings`; el nuestro es `coilgen.analysis.scoring`, con tests de paridad.

- El denominador de la violación es max(|objetivo|, 10⁻⁶).
- Una métrica no finita cuenta como violación infinita.
- Resúmenes que se publican: `mean`, `median`, `p10`, `feasibility_rate_0p9` (S ≥ 0.9) y
  `strict_feasibility`.
- Las métricas se recalculan con DESC sobre el equilibrio DESC de cada instancia
  (`EvalData.desc_equilibrium`), no sobre uno reconstruido desde la frontera.
- **Mallas del evaluador:** 401 puntos fijos por bobina (`LinearGrid(N=200)` son 2N + 1 nodos); error de
  campo en 81 × 161 puntos de la media sección; d_CP, sin signo, en 161 × 161 puntos por periodo.

**Orden de la tabla.** El paper ordena por S media. La tabla de puntuaciones del Space ordena por strict y
después por media. Desde el commit `c60811b` de upstream (2026-11-16), la portada muestra el frente de Pareto de
puntuación frente a coste (tiempo por instancia o número de parámetros). Nuestro pin (`5b925cf`) es anterior;
la diferencia solo afecta al leaderboard, no a la puntuación.

## 2. Contrato ONNX de los envíos

Repositorio público de Hugging Face con un `model.onnx` de 50 MiB como máximo.

| Entradas (sin escalar) | Tipo y forma |
|---|---|
| `boundary_r_cos`, `boundary_z_sin` | float32 `[n_pol, n_tor]` |
| `boundary_r_sin`, `boundary_z_cos` | igual, solo si la frontera no es simétrica |
| `requirement_metrics` | float32 `[4]`: d_CC, d_CP, curvatura, error de campo |
| `n_field_periods`, `n_coils_per_half_period` | escalares int64 |

| Salidas | Forma |
|---|---|
| `coil_x_n`, `coil_y_n`, `coil_z_n` | `[n_bobinas, 2N+1]`, orden de DESC: `[sin N … sin 1, const, cos 1 … cos N]` |
| `currents` | `[n_bobinas]` |

- `n_bobinas` debe ser igual a `n_coils_per_half_period`. Hay que usar ejes dinámicos.
- Metadato `supported_tracks`: `fixed_shape` o `fixed_shape,variable_shape`.
- Lo exporta y valida `scripts/export_onnx.py` (`coilgen.export`).

**Qué cuenta como «un solo pase».** El paper prohíbe optimizar durante la inferencia, pero el contrato solo limita
el archivo, así que hay envíos con un optimizador dentro del grafo. Nuestro criterio de «puro» es D-024 y los casos
dudosos están en el ROADMAP §2.4.

## 3. Baselines del paper

Redes entrenadas solo con el error cuadrático frente a los coeficientes de las bobinas de referencia, **sin pérdida
física**. Ancho 512, 4 capas, AdamW y escalado espectral 1.2^q; cada ensemble tiene 5 redes. Tardan ~0.5 h en 32 núcleos.
Media ± desviación de 3 seeds:

| `fixed_shape` | S media | Strict (%) | `variable_shape` | S media | Strict (%) |
|---|---|---|---|---|---|
| EnsembleResMLP | 0.133 ± 0.027 | 4.4 ± 0.5 | EnsemblePerCoilMLP | 0.137 ± 0.006 | 3.1 ± 0.1 |
| EnsembleMLP | 0.111 ± 0.003 | 2.7 ± 0.2 | EnsembleMaskedMLP | 0.128 ± 0.005 | 2.9 ± 0.2 |
| ResMLP | 0.076 ± 0.017 | 3.8 ± 0.6 | PerCoilMLP | 0.082 ± 0.005 | 2.5 ± 0.1 |
| MLP | 0.067 ± 0.002 | 2.6 ± 0.4 | MaskedMLP | 0.081 ± 0.005 | 2.2 ± 0.3 |

- En `tight`, ninguno acierta una sola instancia; en `medium`, menos del 0.3 %.
- **Fallo dominante: el error de campo**, con una violación mediana de 2.1–2.9.
- Los ensembles suelen cumplir d_CP y curvatura; d_CC falla en todos.
- Nuestra reproducción (ResMLP, MLP y PerCoilMLP) está en `reports/02_fase2_informe.md` §4.1.

**Baseline de círculos** (`phanerozoic/coilstellaration-circle-baseline`): círculos planos de radio 0.3 R0, sin
aprendizaje. Strict 6.6 % en fixed y 5.2 % en variable, más que cualquier baseline del paper. Todos sus aciertos en
fixed son objetivos degenerados: en los sanos saca 0 %. Por eso hay que compararse siempre con él.

## 4. Warm-start: la red como punto de partida del optimizador

Experimento del paper (§3.4 y apéndice B): 1,289 instancias `tight` de `variable_shape`, de 308 fronteras. DESC parte
de la predicción de EnsemblePerCoilMLP o del punto habitual, REGCOIL.

| Iteraciones de DESC | Resultado |
|---|---|
| Hasta 300 | La red gana en S media. Con 100 iteraciones supera a REGCOIL con 200 |
| 200 | Strict 22 % desde la red, más que REGCOIL con 500 (18 %) |
| 500 | REGCOIL gana en S media (0.83 frente a 0.76), pero pierde en strict (18 frente a 27 %) |
| 1000 | Sin diferencia significativa en strict (26 % la red, 25 % REGCOIL) |

**Defectos opuestos:** las bobinas de REGCOIL están bien separadas entre sí, pero demasiado cerca del plasma; las de la
red respetan más el plasma, pero quedan demasiado juntas.

## 5. Leaderboard

Cambia cada pocos días. Las cifras de abajo son de la última foto guardada, la del 2026-12-15
(`reports/leaderboard_snapshots/2026-12-15.md`); se hace otra con `scripts/leaderboard_snapshot.py`.

| Tipo | Envío | Strict fixed | Strict variable |
|---|---|---|---|
| Puro, el mejor de los que hemos clasificado | `phanerozoic/coilstellaration-direct` | 48.7 % | 44.6 % |
| Con optimizador en el grafo | `Carbon787/coilstellaration-interior-portfolio-lm` | 100 % | 100 % |

- Los híbridos llegan al 100 % en las dos pistas. Por eso el ranking no es nuestro objetivo (D-018).
- La clasificación en puros e híbridos y el estudio por instancia cubren los primeros 71 envíos, hasta el 2026-12-01:
  `reports/01b_public_results.md`. Los posteriores no están clasificados: el dataset de resultados no dice de qué tipo son.

## 6. Módulos de upstream

En `external/coilstellaration/src/coilstellaration/`:

| Módulo | Para qué |
|---|---|
| `data_utils.py` | `load_benchmark_dataset(track, stratum, split, n)` (n = 0: todo); `load_ml_baseline_dataframe` |
| `types.py` | `Coilset`, `RequirementMetrics`, `EvalData` |
| `metrics_utils_v2.py` | `evaluate_coilset_metrics(eq, coilset)`: la evaluación oficial con DESC, la parte cara |
| `desc_utils.py`, `coilset_utils.py` | Convierten el equilibrio y las bobinas a objetos de DESC |
| `benchmark/scoring.py`, `scoring_types.py` | Puntuación exacta |
| `machine_learning/` | Modelos de los baselines (Flax NNX), entrenamiento y `predict_coilsets` |
| `data_generation_tasks.py`, `regcoil_utils.py` | Generación del dataset; necesita el binario `regcoil` |

- Incluye un solo checkpoint: `mlp_DHmCARHZ4ay9rsMDPdjVCu3` (`fixed_shape`).
- El código del Space está en `external/coilstellaration/leaderboard/`.
- **`examples/run_benchmark_scoring.py` no funciona:** importa `coilstellaration.examples`, que no está en el paquete, y
  cada instancia recibe un 0 sin avisar. El 2026-12-22 seguía igual en `main`. Alternativa:
  `scripts/quickcheck_score.py`.

## 7. Limitaciones del benchmark

- Bobinas como filamentos: sin grosor, fuerzas, torsión, puertos ni límite de longitud.
- El campo se mide sobre una frontera fija, no sobre el equilibrio de frontera libre que producirían las bobinas.
- Solo plasmas cuasi-isodinámicos (QI).
- Los estratos dependen únicamente del error de campo.
- d_CP no tiene signo: acepta bobinas que atraviesan el plasma (`reports/01b_public_results.md` §B3).
- `loose` está lleno de objetivos degenerados: en el `eval` de fixed, el 48 % tiene ε máximo ≥ 50 %.
