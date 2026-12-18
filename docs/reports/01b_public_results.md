# Fase 1 — Bloque B: los 71 resultados públicos del leaderboard

> Informe técnico (bloque B). Versión pedagógica: `01_fase1_informe.pdf`. Fecha: 2026-12-02.
> Fuente: `proxima-fusion/coilstellaration-bench-results@2ef1e7b` (2026-12-01 19:10 UTC; 71
> envíos de 19 repos y 8 usuarios). **Son instancias del split eval: solo análisis, nunca
> entrenamiento ni ajuste de nada que se vaya a entrenar (D-018).**
> Cifras: `docs/reports/figures/fase1/numbers_block_b.json` (`scripts/fase1/public_results.py`).

## B0. Método

- **Datos por instancia**: un parquet por envío (score, `strictly_feasible`, 4 violaciones,
  tiempo; `coilset_json` no se carga). Tabla maestra instancia × envío en `data/public_results/`.
- **Alineación instancia ↔ fila del dataset** (los parquet solo traen `boundary_id`):
  reconstruimos el orden del evaluador (filas eval del track y estrato, en orden de fichero,
  ordenadas de forma estable por id de frontera; estratos loose, medium, tight). Verificación:
  (i) la secuencia (estrato, frontera) coincide en los 71 envíos y con la reconstrucción; (ii) en
  variable, el nº de bobinas del coilset de círculos coincide con N_C de la fila en el 100 % de las
  8,058 instancias; (iii) en fixed, el cociente entre la distancia bobina–plasma implícita en la
  violación publicada del baseline de círculos y la geométrica es **constante dentro de cada
  frontera** (desviación 10⁻¹⁵) aunque los objetivos cambian de una instancia a otra.
  **Corrección (2026-12-15, Fase 2):** (iii) solo se comprobó con los círculos. Los 22 envíos del
  2026-10-16 (baselines del paper) listan las filas de cada frontera en **otro orden** (`sort_values`
  inestable de pandas). `aligned_instances` lo corrige y los 71 envíos se han verificado con la
  curvatura de los coilsets publicados. Las cifras de este informe están regeneradas; ninguna
  conclusión cambia.
- **Clasificación de enfoques**: `configs/fase1/public_approaches.yaml` = ficha `README.md` de
  cada repo **en el commit enviado** (descargada) + inspección estática del ONNX enviado
  (`coilgen.analysis.onnx_inspect`: nº de nodos recursivo, `Loop`/`If`, inicializadores grandes).
  «Puro» = compatible con nuestro Track A: red de profundidad fija (o fórmula cerrada) **sin
  evaluar física y sin datos embebidos**.
- **Paneles deduplicados** (para no contar 24 veces los baselines del paper ni cada revisión): el
  mejor envío (strict) por (repo, familia); para Proxima, el mejor por tipo de modelo. Fixed: 12
  puros, 18 no puros; variable: 5 y 8. El baseline de círculos se analiza aparte.

## B1. Tabla de enfoques con procedencia

(«Mejor» = mejor envío del repo en esa familia, en fixed_shape; strict variable = mejor envío del
repo en variable_shape; Loop/nodos = máximos del ONNX entre los envíos del grupo.)

| Modelo (repo HF)                                                |   Envíos | Familia                       | Puro (Track A)   |   Mejor strict fixed |   S̄ fixed |   strict tight | strict variable   |   t (ms) | Loop/nodos ONNX   | Método (resumen)                                                                                                                                                                                                                                                                           | Fuente                                                                                                                                                           | Verificado   |
|:----------------------------------------------------------------|---------:|:------------------------------|:-----------------|---------------------:|----------:|---------------:|:------------------|---------:|:------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------|
| `petro-popov/coilstellaration-mlp-v1`                           |        1 | puro supervisado              | sí               |                0.025 |     0.103 |          0     | —                 |        0 | 0/125             | Upstream 4-layer MLP retrained (4,000 steps, MSE), exported with upstream script; 125 nodes, 0 Loop                                                                                                                                                                                        | petro-popov/coilstellaration-mlp-v1@7796552 README                                                                                                               | card+onnx    |
| `mart1401/pinn-resmlp-coilstellaration`                         |        2 | puro supervisado              | sí               |                0.047 |     0.106 |          0     | —                 |        0 | 0/192             | 4-layer pre-norm ResMLP, Fourier order 4, supervised + Sobolev H2 smoothness and curvature barrier fine-tune (no field-error loss); 192 nodes, 0 Loop                                                                                                                                      | mart1401/pinn-resmlp-coilstellaration@095123f README (b055090: identical card)                                                                                   | card+onnx    |
| `proxima-fusion/coilstellaration-models`                        |       24 | baselines del paper (MSE)     | sí               |                0.051 |     0.172 |          0     | 0.032             |        2 | 0/564             | Paper baselines (MLP/ResMLP/PerCoil/Masked, single and ensemble; 3 seeds each), supervised MSE on spectrally scaled coefficients; 109-564 ONNX nodes, 0 Loop                                                                                                                               | arXiv:2611.12689 (baselines section); HF proxima-fusion/coilstellaration-models@6bafa33 (README is a 21-byte stub; per-model JSON configs in the repo)           | paper+onnx   |
| `phanerozoic/coilstellaration-circle-baseline`                  |        1 | círculos (sin aprendizaje)    | sí               |                0.066 |     0.117 |          0     | 0.052             |        0 | 0/44              | No learning: planar circles of radius 0.3 R0 on the midplane circle R0, equal currents; 44 nodes                                                                                                                                                                                           | phanerozoic/coilstellaration-circle-baseline@77e1917 README + make_circle_onnx.py                                                                                | card+onnx    |
| `phanerozoic/coilstellaration-circle-baseline`                  |        1 | heurística geométrica         | no               |                0.165 |     0.2   |          0     | 0.119             |       35 | 0/235             | No learning: circles centred on each plasma cross-section, radius from the d_CP target (x1.03) and enlarged up to 0.45 R0 if d_CC allows; evaluates boundary geometry in the graph (235 nodes)                                                                                             | phanerozoic/coilstellaration-circle-baseline@77e1917 README                                                                                                      | card+onnx    |
| `petro-popov/coilstellaration-direct-phys-resmlp`               |        1 | puro + pérdida física         | sí               |                0.223 |     0.382 |          0     | —                 |        0 | 0/230             | 6-layer pre-norm ResMLP (3.2 M params); MSE warm start (3,000 steps) then differentiable JAX physics loss log1p(v_i/alpha_i) (Biot-Savart field error, 48-pt curvature, clearances, 5 % margin), w_mse 1->0.05, w_phys 0.5->2.5, boundary mixup; ~7 min on a laptop CPU; 230 nodes, 0 Loop | petro-popov/coilstellaration-direct-phys-resmlp@4527437 README                                                                                                   | card+onnx    |
| `phanerozoic/coilstellaration-coil-optimizer`                   |        1 | optimizador desenrollado      | no               |                0.469 |     0.853 |          0.17  | —                 |     2980 | 0/14,511          | Proxima per-coil ensemble seed + 16 LM steps on analytic Jacobians (unrolled, 0 Loop, 14,511 nodes) + planar-circle fallback                                                                                                                                                               | phanerozoic/coilstellaration-coil-optimizer@c9e5be9 README                                                                                                       | card+onnx    |
| `phanerozoic/coilstellaration-direct`                           |        4 | puro + pérdida física         | sí               |                0.487 |     0.742 |          0.119 | 0.446             |        1 | 0/97              | Residual MLP (fixed: model.onnx; 17 shapes: variable.onnx) trained on the 4 requirements via a differentiable model of the metrics, with boundaries blended from pairs of training boundaries; 79-97 nodes, 0 Loop                                                                         | phanerozoic/coilstellaration-direct@44c12b3 README (HEAD); purity verified from ONNX at each submitted commit; training recipe of earlier revisions not verified | onnx         |
| `mart1401/pinn-resmlp-coilstellaration`                         |        1 | optimizador (Loop)            | no               |                0.527 |     0.844 |          0.502 | —                 |      831 | 3/2,094           | PINN-ResMLP warm start (order 4) + analytic Gauss-Newton/LM on Biot-Savart residuals in ONNX Loop (order 6); 3 Loop. Card reports local checks on eval-split instances (30 rows)                                                                                                           | mart1401/pinn-resmlp-coilstellaration@3f4e9a6 README                                                                                                             | card+onnx    |
| `Oursdesvosges/coilstellaration-phys-resnet-loopfree-universal` |        2 | física desenrollada           | no               |                0.711 |     0.884 |          0.463 | 0.694             |      622 | 0/67,022          | FiLM PhysResNet with differentiable corrector stages + neural-REGCOIL / conformal-atlas warm starts + unrolled Gauss-Newton (6 steps, a7dac8f; If-gated, b567ab4) or 20 unrolled augmented-Lagrangian stages (aa5424a, 69b032d, 98d0373); Loop = 0 but physics in the graph                | Oursdesvosges/coilstellaration-phys-resnet-loopfree-{fixed,universal} README at each commit                                                                      | card+onnx    |
| `phanerozoic/coilstellaration-direct`                           |        5 | corrector (física, sin bucle) | no               |                0.786 |     0.946 |          0.639 | 0.781             |      645 | 0/36,524          | Residual MLP + corrector network that reads the field error and clearances (and, for corrected_variable, penalty gradients) of the first coilset; physics evaluated once in the graph, no Loop (1,203-36,524 nodes)                                                                        | phanerozoic/coilstellaration-direct@44c12b3 README (HEAD); no README at earlier commits -> description of earlier revisions inferred from HEAD card + ONNX       | onnx         |
| `Oursdesvosges/coilstellaration-phys-resnet-lm-universal`       |        2 | optimizador (Loop)            | no               |                0.882 |     0.972 |          0.805 | 0.862             |      621 | 4/53,159          | PhysResNet + neural-REGCOIL warm start + augmented-Lagrangian solver in ONNX Loop (+ dual-FISTA minimum-displacement repair in v5)                                                                                                                                                         | Oursdesvosges/coilstellaration-phys-resnet-lm-{fixed,universal} README at each commit                                                                            | card+onnx    |
| `Oursdesvosges/coilstellaration-phys-resnet-loopfree-fixed`     |        3 | física desenrollada           | no               |                0.9   |     0.977 |          0.846 | —                 |     1143 | 0/117,309         | FiLM PhysResNet with differentiable corrector stages + neural-REGCOIL / conformal-atlas warm starts + unrolled Gauss-Newton (6 steps, a7dac8f; If-gated, b567ab4) or 20 unrolled augmented-Lagrangian stages (aa5424a, 69b032d, 98d0373); Loop = 0 but physics in the graph                | Oursdesvosges/coilstellaration-phys-resnet-loopfree-{fixed,universal} README at each commit                                                                      | card+onnx    |
| `Carbon787/coilstellaration-flow-lm-two-start`                  |        1 | generativo + optimizador      | no               |                0.917 |     0.972 |          0.993 | —                 |     1905 | 10/7,797          | Conditional flow matching (16 Euler steps, 2 fixed latent draws) proposes starts; LM loops adapted from a-hernandez refine them; retry rule on a physics check                                                                                                                             | Carbon787/coilstellaration-flow-lm-{two-start,retry-2,retry-3} README                                                                                            | card+onnx    |
| `Carbon787/coilstellaration-flow-lm-retry-2`                    |        1 | generativo + optimizador      | no               |                0.928 |     0.98  |          0.997 | —                 |     2247 | 15/12,690         | Conditional flow matching (16 Euler steps, 2 fixed latent draws) proposes starts; LM loops adapted from a-hernandez refine them; retry rule on a physics check                                                                                                                             | Carbon787/coilstellaration-flow-lm-{two-start,retry-2,retry-3} README                                                                                            | card+onnx    |
| `Carbon787/coilstellaration-flow-lm-retry-3`                    |        1 | generativo + optimizador      | no               |                0.933 |     0.983 |          0.998 | —                 |     2597 | 20/15,472         | Conditional flow matching (16 Euler steps, 2 fixed latent draws) proposes starts; LM loops adapted from a-hernandez refine them; retry rule on a physics check                                                                                                                             | Carbon787/coilstellaration-flow-lm-{two-start,retry-2,retry-3} README                                                                                            | card+onnx    |
| `phanerozoic/coilstellaration-coil-optimizer`                   |        3 | optimizador (Loop)            | no               |                0.936 |     0.983 |          0.923 | 0.912             |      544 | 34/466,468        | Per-coil ensemble seed + LM in ONNX Loop (1 Loop, no coilset database)                                                                                                                                                                                                                     | phanerozoic/coilstellaration-coil-optimizer@eefb878 README + ONNX                                                                                                | onnx         |
| `Oursdesvosges/coilstellaration-phys-resnet-lm-fixed`           |        4 | optimizador (Loop)            | no               |                0.958 |     0.992 |          0.941 | —                 |     1518 | 2/106,686         | PhysResNet + neural-REGCOIL warm start + augmented-Lagrangian solver in ONNX Loop (+ dual-FISTA minimum-displacement repair in v5)                                                                                                                                                         | Oursdesvosges/coilstellaration-phys-resnet-lm-{fixed,universal} README at each commit                                                                            | card+onnx    |
| `wolfoftizirane/Coilstellaration-screened-projection`           |        1 | optimizador (Loop)            | no               |                0.974 |     0.987 |          0.989 | 0.947             |      385 | 340/346,599       | Residual MLPs + LM corrector + compatibility projection (QP by ADMM) with screening on worst field nodes; 340 Loop                                                                                                                                                                         | wolfoftizirane/Coilstellaration-screened-projection@3d4b5da README                                                                                               | card+onnx    |
| `phanerozoic/coilstellaration-coil-optimizer`                   |        3 | optimizador + retrieval       | no               |                0.976 |     0.996 |          0.971 | —                 |     3442 | 4/86,480          | Retrieval of training coilsets (all 53,206 fixed-shape coilsets in fp16: ONNX initializer (53206, 225)) + per-coil ensemble seed + multi-start LM in ONNX Loop + planar circles                                                                                                            | phanerozoic/coilstellaration-coil-optimizer@be28d2e README; ONNX at f386d7f/3a379d1/5c1d406                                                                      | card+onnx    |
| `wolfoftizirane/Coilstellaration-resmlp-lm-fixed`               |        1 | optimizador (Loop)            | no               |                0.989 |     0.999 |          0.975 | —                 |     1149 | 3/21,489          | Residual MLP + LM corrector in the graph (+ minimum-displacement repair step in the -repair version)                                                                                                                                                                                       | wolfoftizirane/Coilstellaration-resmlp-lm-fixed@4c97a6d, -repair-fixed@e46f0dd README                                                                            | card+onnx    |
| `Oursdesvosges/coilstellaration-coil-optimizer`                 |        2 | optimizador + retrieval       | no               |                0.989 |     0.998 |          0.994 | 0.924             |     1919 | 51/447,355        | Fork of the phanerozoic optimizer: train-split coilset database (53,206 rows at 3e65871; 17,375-row per-shape DB at 7741a89) + per-coil ensemble prior + multi-start LM with CG solves                                                                                                     | Oursdesvosges/coilstellaration-coil-optimizer@3e65871 and @7741a89 README                                                                                        | card+onnx    |
| `a-hernandez/coilstellaration-net-lm`                           |        5 | optimizador (Loop)            | no               |                0.997 |     0.999 |          0.999 | 0.996             |      583 | 180/108,326       | Per-coil network (ported from upstream, retrained on train) + LM in ONNX Loop with early stop on the scorer's grids (+ circle shortcut at ad864c5)                                                                                                                                         | a-hernandez/coilstellaration-net-lm README at each commit                                                                                                        | card+onnx    |
| `wolfoftizirane/Coilstellaration-resmlp-lm-repair-fixed`        |        1 | optimizador (Loop)            | no               |                1     |     1     |          1     | —                 |     1600 | 5/10,123          | Residual MLP + LM corrector in the graph (+ minimum-displacement repair step in the -repair version)                                                                                                                                                                                       | wolfoftizirane/Coilstellaration-resmlp-lm-fixed@4c97a6d, -repair-fixed@e46f0dd README                                                                            | card+onnx    |

(Tabla generada por `scripts/fase1/public_results.py` en `docs/reports/figures/fase1/approaches_table.md`; aquí copiada.)

Notas de procedencia:

- `proxima-fusion/coilstellaration-models` (24 envíos, commit `6bafa33`): **los baselines del
  paper sí están en el dataset de resultados** (en contra de lo que decía `CLAUDE.md`): 8 tipos ×
  3 semillas. Su ficha es un esbozo de 21 bytes; la descripción viene del paper.
- `phanerozoic/coilstellaration-direct`: la ficha solo existe en HEAD (`44c12b3`). Para las
  revisiones anteriores la **pureza** está verificada por el ONNX (79–97 nodos, 0 `Loop`), pero la
  receta de entrenamiento se toma de la ficha de HEAD (**no verificada** para esas revisiones).
- `corrected*.onnx` (misma repo): no tiene `Loop`, pero evalúa error de campo y distancias de la
  primera predicción dentro del grafo (1,203–36,524 nodos) ⇒ física en el grafo (no Track A).
- `Oursdesvosges/...-loopfree-*`: `Loop = 0` pero 20 etapas de Lagrangiano aumentado (o
  Gauss–Newton) desenrolladas: 27,732–117,309 nodos. Sin bucles ≠ un solo pase.
- Retrieval verificado en el grafo: inicializador `(53206, 225)` = los 53,206 coilsets fixed del
  train en fp16 (`phanerozoic/...-coil-optimizer` f386d7f/3a379d1/5c1d406;
  `Oursdesvosges/...-coil-optimizer` 3e65871); `(17375, 225)` en 7741a89.
- `mart1401` 3f4e9a6: su ficha dice que hizo comprobaciones locales **sobre instancias del split
  eval** (30 filas). Lo señalamos; no cambia nuestro análisis.
- Todos los terceros declaran `no_eval_training = true` en el JSON de envío (autodeclaración).

## B2. Dificultad real por instancia y núcleo duro

| | fixed (2,771) | variable (8,058) |
|---|---:|---:|
| resueltas (strict) por **algún** envío | **100 %** | 99.84 % (13 sin resolver) |
| por algún modelo **puro** | 48.7 % | 44.6 % |
| por el **mejor** puro | 48.7 % (`phanerozoic/direct@083eae4:model`) | 44.6 % (`@dfbb872:variable`) |
| por los círculos | 6.6 % | 5.2 % |

Tasa media de resolución del panel por estrato (fixed): puros **21.4 % / 3.3 % / 1.0 %**
(loose/medium/tight); no puros 89 % / 81 % / 79 %. «Algún puro» resuelve 93 % / 34 % / 12 %.

**No hay núcleo duro para los híbridos** (en fixed, toda instancia la resuelve al menos uno). El
núcleo duro es de los **modelos puros**: el 51 % de las instancias fixed no lo resuelve ningún
modelo puro, y son sobre todo tight y medium.

**¿Qué predice la dificultad?** Spearman de la tasa de resolución pura con: ε objetivo **+0.79**,
d_CP objetivo −0.55, L∇B −0.25, el resto |ρ| < 0.13. Para el panel híbrido, ε +0.49 y d_CP −0.23.
Una regresión logística (validación cruzada agrupada por frontera) predice «algún puro la
resuelve» con AUC **0.94** (fixed) / 0.96 (variable) usando objetivos + descriptores de frontera,
frente a 0.87 / 0.90 con solo el estrato. Coeficientes estandarizados dominados por log ε (4.4),
aspecto (1.0) y L∇B (0.9). En variable, N_FP y N_C apenas importan (tasa pura 0.10–0.12 en todas
las celdas; híbrida 0.77–0.79).

![Dificultad fixed](figures/fase1/b1_difficulty_fixed_shape.png)

## B3. ¿Reflejan los estratos la dificultad real?

**Para modelos puros, sí** (y casi por definición: el estrato es el tercil del error de campo de la
referencia, y el objetivo ε es la variable que más pesa). **Para optimizadores, apenas**: la tasa
híbrida cae solo de 0.89 a 0.79 de loose a tight y es casi plana en ε (figura B1, derecha). El
estrato mide «lo exigente que es el objetivo de campo», no lo difícil que es la instancia para un
método con física. Además, el estrato loose está lleno de objetivos degenerados (bloque A: 48 % con
ε_max ≥ 50 %), lo que explica que los círculos resuelvan el 17.9 % de loose y el 0 % del resto.

**Los círculos «factibles» atraviesan el plasma.** En el 61 % de las 184 instancias fixed (y el
48 % de las 421 variables) que el baseline de círculos resuelve con factibilidad estricta, la
circunferencia de radio 0.3 R0 **corta la sección del plasma** en su plano (algún punto de la
frontera queda a más de 0.3 R0 del centro). La métrica d_CP es una distancia mínima sin signo,
calculada en una rejilla discreta, y no detecta bobinas que cruzan el plasma; con objetivos d_CP
degenerados (< 0.05 a) esas instancias se dan por buenas. Es un defecto del benchmark que conviene
comunicar a los organizadores (feedback, ROADMAP §8.3), y un aviso para nuestra pérdida: d_CP debe
llevar signo (dentro/fuera) para no aprender soluciones que atraviesan el plasma.

## B4. Taxonomía de fallos

Fracción de los fallos (instancias no strict) en que cada métrica está violada, por familia (fixed):

![Fallos fixed](figures/fase1/b2_failures_fixed_shape.png)

- **Puros**: ε violada en 89–95 % de sus fallos y dominante (máx v/α) en 69–91 %. Los baselines del
  paper fallan además d_CC (64 %); la pérdida física la arregla (18 %) pero no ε.
- **Optimizadores con `Loop`**: fallos repartidos (d_CC 49 %, ε 49 %); cuando fallan, la violación
  mediana de ε es 0 (fallan por márgenes geométricos pequeños).
- **Física desenrollada**: falla más d_CP (65 %) y κ (49 %) que ε.
- **Círculos**: d_CP en el 98 % (bobinas demasiado cerca o cortando el plasma) y ε en el 95 %.
- **Correlación de los fallos** (coeficiente φ entre indicadores de fallo, panel fixed): puro–puro
  **0.38**, híbrido–híbrido 0.12, puro–híbrido 0.09. Los modelos puros fallan **en las mismas
  instancias**.

![Correlación de fallos](figures/fase1/b3_failure_corr_fixed.png)

## B5. Hueco puro–híbrido

- **24 % de las instancias fixed** (674) las resuelve ≥ 80 % del panel no puro y ningún modelo
  puro; 54 % tight, 41 % medium, 4 % loose. En variable: 19.6 % (1,578).
- En esas instancias el mejor puro falla ε en el 92 % (violación mediana 0.36), d_CC en el 19 %.
- Del total de fallos del mejor puro, el **62 %** falla *solo* ε; la violación mediana de ε al
  fallar es 0.59 (59 % por encima del objetivo), y solo el **8 %** de los fallos tiene ε dentro del
  10 %. **El hueco no se cierra con márgenes finos: falta precisión de campo de un orden de
  magnitud.**
- **Oráculo best-of-K entre modelos puros existentes**: la unión de los 12 puros resuelve lo
  mismo que el mejor, 48.7 % (variable 44.6 %). Elegir entre los modelos puros actuales
  no aporta nada: fallan igual (ver φ). La diversidad tendría que venir de modelos distintos.

![Hueco](figures/fase1/b4_gap_fixed.png)

## B6. Calidad–coste y frente de Pareto

Frente strict vs. tiempo medio por instancia (fixed): círculos 0.066 (≈0 ms) → `petro-popov`
0.22 (0.4 ms) → `phanerozoic/direct` 0.44–0.49 (0.4–0.5 ms) → corrector 0.62 (60 ms) … 0.71 (268
ms) → `screened-projection` 0.974 (385 ms) → `net-lm` 0.997 (583 ms) → `resmlp-lm-repair` 1.000
(1.6 s). **Entre 0.5 ms y 60 ms no hay nada**, y por debajo de 1 ms el techo es 0.49. Evolución:
el mejor puro no mejora desde el 2026-11-12 (0.487); el mejor híbrido pasa de 0.79 (11-11) a 1.0
(11-21).

![Calidad-coste](figures/fase1/b5_quality_cost.png)

## B7. Robustez estadística del ranking

Bootstrap por fronteras (1,000 réplicas; las instancias de una misma frontera están
correlacionadas):

| # | envío | strict | IC 95 % | P(1.º) |
|---:|---|---:|---|---:|
| 1 | `wolfoftizirane/...-resmlp-lm-repair-fixed@e46f0dd` | 1.000 | [1.000, 1.000] | 1.00 |
| 2 | `a-hernandez/coilstellaration-net-lm@f731426` | 0.997 | [0.994, 0.999] | 0.00 |
| 3 | `Oursdesvosges/coilstellaration-coil-optimizer@3e65871` | 0.989 | [0.982, 0.995] | 0.00 |
| 4 | `wolfoftizirane/...-resmlp-lm-fixed@4c97a6d` | 0.989 | [0.983, 0.994] | 0.00 |
| 5 | `a-hernandez/coilstellaration-net-lm@a5cdcfe` | 0.981 | [0.972, 0.988] | 0.00 |

Los puestos 1 y 2 son robustos; del 3 al 10 los intervalos se solapan (rangos 3–5, 5–8, 6–9...).
Kendall τ entre el ranking por strict y por media (71 envíos): 0.90; con y sin el estrato loose:
0.89. **El estrato loose sí cambia la lectura de los modelos débiles**: los círculos superan en
strict a los 24 baselines del paper (0.066 frente a ≤ 0.051) y en media a 15 de 24; sin loose,
los círculos tienen 0.000 y el mejor baseline 0.003.

![Bootstrap](figures/fase1/b6_ranking_bootstrap.png)

## B8. Técnicas de los mejores puros y lo que no se ha probado

| Técnica | Quién (puro) | Efecto observado |
|---|---|---|
| MSE en coeficientes con escalado 1.2^q | baselines del paper, `petro-popov/mlp-v1`, `mart1401` | strict ≤ 0.05; falla ε y d_CC |
| Suavidad Sobolev + barrera de curvatura (sin campo) | `mart1401` 095123f/b055090 | strict 0.02–0.05 |
| MSE de arranque + pérdida física diferenciable (hinge log1p(v/α), margen 5 %) + mixup de fronteras | `petro-popov/direct-phys-resmlp` | 0.22 strict; tight 0 |
| Entrenamiento directo contra un modelo diferenciable de las 4 métricas + mezcla de fronteras, MLP residual ancho (7–16 M) | `phanerozoic/direct` | **0.49** strict, tight 0.12 (mejor puro) |

**No probado por ningún envío puro** (candidatas a nuestra aportación, por prioridad):

1. **A5 — Multimodalidad**: ningún puro modela varios modos; la familia más cercana (Carbon787,
   *flow matching*) lo usa solo como semilla de un LM. El bloque A muestra no unicidad real
   (0.59 a entre soluciones de la misma frontera con requisitos casi iguales) y B5 muestra que la
   unión de los puros actuales no aporta: hace falta diversidad *dentro* de un modelo
   (multi-hipótesis + selector aprendido, o generativo destilado).
2. **A4 — Hindsight relabeling / aumento por física**: nadie reutiliza los 266,549 coilsets
   REGCOIL ni los 13,433 DESC sin métricas, ni reetiqueta sus propias salidas con r = g(c).
3. **A6 — Parametrización con sesgo físico**: nadie predice residuos sobre una plantilla
   (p. ej. los círculos de *clearance*, que ya aciertan d_CP) ni restringe las bobinas a una
   superficie de bobinado.
4. **A3 — Canonicalización**: descartada en el bloque A (el dataset ya es canónico en orden y
   orientación; el origen de `t` no es una simetría del evaluador).
5. Ningún envío puro informa de **precisión de ε por debajo del 10 %** sistemática; el objetivo
   operativo para un puro es bajar la violación mediana de ε al fallar de ~0.6 a < 0.1.

## Limitaciones

Clasificación basada en fichas (autodescripción) + estructura del grafo; no ejecutamos los ONNX.
Las fichas de revisiones antiguas de `phanerozoic/direct` no existen. Paneles «mejor por repo y
familia» eligen el mejor *en eval* (es análisis, no selección de modelo). El tiempo de inferencia es
el que mide el evaluador del Space (máquina y carga no controladas).

## Reproducir

```bash
uv run python scripts/fase1/public_results.py   # ≈1 min con la caché; descarga 3 GB la 1.ª vez
```
