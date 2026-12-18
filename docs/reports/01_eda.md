# Fase 1 — Bloque A: EDA del dataset CoilStellaration

> Informe técnico de la Fase 1 (bloque A). Versión pedagógica y extendida: `01_fase1_informe.pdf`.
> Fecha: 2026-12-02. Autor: Claude (Opus 5.5, subagente de la Fase 1) para Miguel Becerra.
> Todas las cifras salen de `docs/reports/figures/fase1/numbers_block_a.json` y
> `numbers_desc.json`, regenerables con los comandos de la sección «Reproducir».

## Datos y revisiones

| Fuente | Revisión fijada (`configs/data.yaml`) | Uso |
|---|---|---|
| `proxima-fusion/coilstellaration` (`results`, `coilsets`, `requirements`) | `f505cc8` (la misma que fija upstream) | todo el bloque A |
| `proxima-fusion/constellaration` (`default`) | `3346bef` (la de upstream) | fronteras `r_cos`, `z_sin`, métricas de frontera, ids de equilibrio DESC |
| `proxima-fusion/coilstellaration-bench-results` | `2ef1e7b` (2026-12-01, 71 envíos) | solo bloque B (análisis) |

Nunca se descargó el subset `metrics` (213 GB). Cargador: `coilgen.data` (lectura por columnas con
`pyarrow`; los 177,341 coilsets DESC y los 266,549 REGCOIL se decodifican una vez a `.npy`
memory-mapped en `data/coilsets/`, ~0.5 y ~0.8 GB).

## A1. Recuentos, tracks y estratos (reconstrucción exacta)

| | train | eval |
|---|---:|---:|
| muestras (pares frontera × requisitos) | 253,250 | 13,299 |
| fronteras | 14,496 en total | |
| `fixed_shape` (benchmark) | **53,206** | **2,771** |
| `variable_shape` (benchmark) | **155,850** | **8,058** |

Los cuatro recuentos coinciden **exactamente** con el paper (test `tests/test_data_network.py`).
La regla (la misma que aplica el cargador de upstream, `data_utils.load_benchmark_dataframe`):
fila del track **y** con estrato **y** con coilset DESC y objetivos no nulos.

**Discrepancias resueltas:**

1. *102,641 filas sin estrato* = 89,208 sin coilset DESC (la optimización DESC no terminó / se
   descartó) + **13,433 con coilset DESC pero sin métricas DESC** (`desc_metrics_id` nulo). Sin
   métricas no hay error de campo medio y, por tanto, ni estrato ni objetivos.
2. *Track variable 168,576 / 8,765 vs 155,850 / 8,058*: la columna `benchmark/variable_shape_track`
   vale `True` para **todo** coilset DESC, pero el benchmark exige además estrato. La diferencia
   (12,726 + 707 = 13,433) son exactamente esos coilsets sin métricas. **La hipótesis anterior
   (filtro `meets_relative_error_thresholds`) es falsa**: ese filtro daría 131,849 / 6,862 (es el
   que usa upstream para *entrenar* sus baselines variables, no para definir el benchmark).
3. *Celdas vacías (N_FP, N_C) = (3,7), (3,8), (5,8)*: (3,7) tiene 10,463 coilsets DESC y (5,8)
   2,701, todos **sin métricas DESC** (son 13,164 de los 13,433 anteriores); (3,8) no tiene ningún
   coilset DESC (12,270 muestras, 0 DESC). Por eso no entran al benchmark. Esos coilsets sin
   métricas podrían servir como datos de entrenamiento extra si se les calculan métricas (A4).
4. *Rango de d_CC/a*: el requisito **muestreado** (`reqs/normalized_min_coil_to_coil_distance`) va
   de 0.10 a 0.70 (la ficha de HF tiene razón; el 0.3–0.7 del paper no se corresponde con los
   datos). Pero ojo: **los objetivos del benchmark no son los requisitos muestreados** sino las
   métricas que alcanzó DESC (ver A2).

**Estratos.** Terciles de `desc_metrics/normalized_field_error/mean` sobre las 163,908 filas con
métricas (train + eval, ambos tracks): umbrales **0.3064 %** y **1.2538 %**, 54,636 filas por
estrato; nuestra reasignación coincide al 100 % con la columna. En el split eval fixed:
tight 884 / medium 861 / loose 1,026 (no son terciles exactos del eval).

**Retención DESC por N_FP** (fracción de muestras con coilset DESC / que entran al benchmark):
N_FP=2 99.2 % / 99.1 %; 3 86.0 % / 75.8 %; 4 52.0 % / 51.9 %; 5 35.9 % / 31.8 %.

## A2. Convenciones, objetivos y su distribución

**Convenciones verificadas.**

- Coeficientes de bobina: `FourierXYZCoil` de DESC, `[sin N … sin 1, const, cos 1 … cos N]`,
  **N = 7 en todos los coilsets DESC**; los REGCOIL llegan a **orden 10** (21 modos).
- Solo se guardan las N_C bobinas únicas de medio periodo; DESC (`CoilSet(sym=True)`) añade la
  imagen por simetría de stellarator reflejando por el plano φ = π/N_FP y por z = 0, en orden
  inverso y con corriente −I (verificado numéricamente contra DESC en `tests/test_curves.py`), y
  rota N_FP veces. Las bobinas únicas tienen el centroide en (0, π/N_FP) en el 99.3 % de los coilsets.
- Fronteras: `R = Σ r_cos[m,n] cos(mθ − N_FP n φ)`, `Z = Σ z_sin[m,n] sin(mθ − N_FP n φ)`,
  arrays 5×9 (m = 0..4, n = −4..4), `r_cos[0, n=0] = R0 = 1 m`.
- Normalización: R = 1 m; corrientes reescaladas para B0 ≈ 1 T (campo medio en el eje: mediana
  0.994 T, p1–p99 0.957–1.032 T). Las métricas normalizadas dividen/multiplican por el radio menor
  `a` que calcula DESC sobre el equilibrio (`desc_metrics/minor_radius`).
- Objetivos = métricas alcanzadas por la referencia (`row_to_requirement_metrics`): d_CC/a, d_CP/a,
  a·κ_max = máx(κ_max, −κ_min) (las curvaturas se guardan con signo), ε_max.

**Los objetivos no son los requisitos muestreados.** DESC cumple el requisito muestreado solo en
el 35 % (d_CC), 55 % (d_CP) y 14 % (κ) de los casos; el cociente alcanzado/muestreado tiene
mediana ≈ 1 pero colas enormes (p10 de d_CP: 0.06). El benchmark evita el problema usando lo
alcanzado como objetivo: toda instancia es factible por construcción.

**Objetivos degenerados (sobre todo en `loose`).** En el eval fixed, del estrato loose: 94 % tiene
ε_max ≥ 10 %, **48 % tiene ε_max ≥ 50 %**, 38 % d_CP/a < 0.05 y 18 % a·κ ≥ 10 (máximo en todo
el dataset: 1.4·10⁸). En tight/medium casi no hay. Estas referencias son coilsets malos (bobinas
pegadas al plasma, quiebros), y sus objetivos son fáciles de dominar.

![Objetivos por estrato](figures/fase1/a2_targets_by_stratum.png)

![Objetivos por N_FP](figures/fase1/a2_targets_by_nfp.png)

**Correlaciones (Spearman, filas del benchmark):** log ε ↔ d_CP: −0.65 (bobinas más lejos del
plasma ⇒ peor campo); log ε ↔ L∇B (longitud de escala del gradiente de B de la frontera): −0.54
(fronteras con L∇B corto son más difíciles, como predicen Kappel–Landreman); d_CP ↔ N_FP −0.38;
L∇B ↔ aspecto +0.50. N_C apenas correlaciona con nada (|ρ| ≤ 0.3, y solo con N_FP por diseño).
Los estratos están equilibrados entre N_FP (31–37 % por celda).

![Correlaciones](figures/fase1/a2_spearman.png)

## A3. Simetrías gauge: ¿es canónico el dataset?

| Pregunta | Respuesta | Evidencia |
|---|---|---|
| ¿Orden de bobinas canónico (φ creciente)? | **Sí, casi siempre**: 99.0 % de los coilsets | `numbers_block_a.json:gauge_desc` |
| ¿Orientación consistente? | **Sí**: 98.8 % de las bobinas con la misma orientación; 94.1 % de los coilsets uniformes | ídem |
| ¿Origen de `t` consistente? | **No**: ángulo poloidal de r(0) con desviación circular de 57° (media 173°, lado interior); dentro de un coilset sí es coherente (10°); igual en REGCOIL (57°) ⇒ se hereda del arranque REGCOIL | ídem, `a3_gauge.png` |
| ¿Corrientes iguales en un coilset? | **No**: solo el 0.4 %; dispersión relativa mediana 3.8 %, p90 15 %; 1.4 % de coilsets con cambio de signo | ídem |
| ¿Escala global de corrientes irrelevante? | **Sí, exactamente** (DESC): ×2 en todas las corrientes deja las 4 métricas iguales a 1e−15 | `numbers_desc.json:gauge` |
| ¿Permutación y orientación (con −I) son simetrías del evaluador? | **Sí, exactas** (1e−15) | ídem |
| ¿Desplazar el origen de `t` es una simetría del evaluador? | **No exactamente**: el evaluador muestrea cada bobina en 401 puntos fijos de `t`; desplazarlos cambia κ_max hasta un **0.79 %**, d_CC 0.17 %, d_CP 0.01 % (ε no cambia). En 1 de 3 instancias basta para perder la factibilidad estricta | ídem |

![Gauge](figures/fase1/a3_gauge.png)

**Decisión A3 (D-021):** no canonicalizar los objetivos en el espacio de coeficientes. El
dataset ya es canónico en orden y orientación, y el origen de `t` *no* es una simetría inocua
para el evaluador (los objetivos de curvatura y distancias dependen de los puntos de muestreo en
que DESC optimizó). Un prototipo de canonicalización (orden por φ, orientación, origen en el punto
de R máximo) **aumenta** la distancia en coeficientes entre coilsets de la misma frontera (×1.12
en mediana). Se mantiene la representación del dataset; si se usa una pérdida geométrica invariante,
será auxiliar, y la evaluación de κ/distancias del modelo debe usar la misma rejilla de 401 puntos.

## A4. Multimodalidad real

300 fronteras del train propio (fixed): 1,539 pares de coilsets de la misma frontera.

- Distancia de Chamfer media entre bobinas emparejadas (normalizada por `a`): mediana **0.75 a**
  (p10–p90: 0.33–1.62 a). Entre fronteras distintas: 1.68 a (0.97–2.57 a).
- Con requisitos muy parecidos (distancia estandarizada < 0.5; 395 pares): mediana **0.59 a**.
- Correlación de Spearman entre distancia de requisitos y distancia geométrica: 0.44.

**Punto medio con DESC** (30 pares de la validación propia con requisitos casi idénticos, distancia
estandarizada mediana 0.014; 60 evaluaciones): la media de los dos coilsets da S̄ 0.30 (mediana
0.18) y 1/60 strict (IC 95 % 0.003–0.09); viola κ en el 70 %, d_CC en el 68 % y ε en el 62 %
(`numbers_desc.json:midpoint`). Parte del efecto se debe a parametrizaciones distintas (origen de
`t`), que es justo lo que ve una regresión MSE.

**Respuesta:** requisitos parecidos ⇒ bobinas *algo* parecidas, pero la dispersión es enorme:
dos soluciones válidas de la misma frontera con casi los mismos requisitos difieren típicamente en
más de media radio menor. La no unicidad es **real** (no solo gauge), y regresar a la media es
regresar a un punto entre modos.

![Multimodalidad](figures/fase1/a4_multimodality.png)

## A5. Espectro de Fourier y el escalado 1.2^q

- Bobinas DESC: la amplitud mediana por modo cae un factor **~1.7 por modo** (n = 1 → 7: 0.45 →
  0.016 m). El escalado espectral de los baselines (×1.2^|n| antes del MSE) es mucho más plano
  que el espectro real: tras escalar, los modos altos siguen pesando ~1/8 de n = 1, así que el MSE
  está dominado por los modos bajos. Esto es razonable para la geometría, pero κ depende de n²
  y es justo lo que fallan los baselines.
- DESC añade alta frecuencia: en n = 7 su amplitud mediana es ~5× la del arranque REGCOIL. La
  RMS (no la mediana) de n = 7 *sube* respecto a n = 6: hay coilsets atípicos con mucha energía
  en el último modo (los de curvatura degenerada).
- Fronteras: amplitud RMS 0.30 / 0.068 / 0.020 / 0.006 m para q = máx(|m|,|n|) = 1..4 (factor
  ~3.5 por modo).
- El modo de escalado de DESC usado en la generación (`reqs/desc_x_scale_mode`: auto/ess_1/ess_2/
  ess_inf, ~25 % cada uno) apenas cambia el espectro (`auto` algo más bajo en n ≤ 4).

![Espectros](figures/fase1/a5_spectrum.png)

## A6. Escalera de baselines triviales

120 instancias del **split de validación propio** (60 fixed + 60 variable sin la celda 3×5; 20 por
estrato, como mucho una por frontera, elegidas por hash), evaluadas con DESC (el mismo código que
el leaderboard). Los dos últimos peldaños no necesitan DESC: sus coilsets viven en la propia
frontera, así que sus métricas guardadas son exactas (salvedad: suponemos que las métricas REGCOIL
del dataset se calcularon con el mismo código). IC 95 %: bootstrap para S̄, Wilson para strict.

| peldaño | fixed S̄ [IC 95 %] | fixed strict [IC 95 %] | variable S̄ | variable strict |
|---|---|---|---|---|
| círculos 0.3 R0 (réplica de `phanerozoic/...-circle-baseline`) | 0.045 [0.012, 0.090] | 0/60 [0, 0.06] | 0.111 [0.049, 0.188] | 5/60 [0.04, 0.18] |
| coilset medio de la celda (N_FP, N_C) del train propio | 0.023 [0.000, 0.061] | 1/60 [0.00, 0.09] | 0.086 [0.029, 0.154] | 3/60 [0.02, 0.14] |
| vecino más próximo (3 fronteras más cercanas, luego requisitos más cercanos) | 0.062 [0.025, 0.110] | 1/60 [0.00, 0.09] | 0.120 [0.059, 0.191] | 2/60 [0.01, 0.11] |
| REGCOIL de la misma muestra (arranque del pipeline; sin DESC) | 0.039 [0.009, 0.080] | 1/60 [0.00, 0.09] | 0.039 [0.009, 0.079] | 1/60 [0.00, 0.09] |
| coilset DESC de la **misma frontera** con requisitos más cercanos (sin DESC; usa la frontera verdadera) | 0.495 [0.418, 0.576] | 4/60 [0.03, 0.16] | 0.396 [0.319, 0.482] | 2/60 [0.01, 0.11] |
| referencia (por construcción) | 1 | 60/60 | 1 | 60/60 |

![Escalera](figures/fase1/a6_ladder.png)

Lectura:

- **Todo lo trivial puntúa S̄ ≤ 0.12 y casi solo en loose**; en tight y medium, 0 aciertos
  estrictos en los cuatro primeros peldaños (0/40 por peldaño y track). Violaciones medianas del
  vecino más próximo (fixed): ε 4.7, d_CP 0.18; del coilset medio: ε 26.6, d_CP 0.99, κ 4.5 (la
  media de coilsets no es un coilset: bobinas que cortan el plasma y con quiebros).
- **Círculos en validación vs. eval oficial**: 0/60 strict en fixed (IC [0, 0.06]) frente a 6.6 %
  en el eval completo (2,771 instancias); en loose, 0/20 frente a 17.9 %. Con n = 20 la probabilidad
  de 0 aciertos si la tasa real fuese 17.9 % es ~2 %: diferencia algo sorprendente pero compatible
  con muestreo + que nuestro loose tenga menos objetivos degenerados; no la interpretamos más.
  En variable (sin 3×5): 8.3 % vs. 5.2 % del eval.
- **El peldaño «misma frontera» es el más informativo**: incluso conociendo la frontera verdadera y
  tomando una solución DESC con requisitos parecidos, S̄ ≈ 0.4–0.5 pero **strict solo 3–7 %**
  (en todo el train fixed, 7.6 %; el oráculo que elige la mejor solución hermana llega al 28.5 %).
  La factibilidad estricta exige dominar a la referencia en las cuatro métricas a la vez; una
  solución «parecida» casi nunca lo hace. Un modelo tiene que **apuntar dentro** de la región
  factible, no a la referencia.
- Cifras completas (incluidas las del dataset entero para REGCOIL y misma frontera):
  `numbers_desc.json:ladder` y `numbers_block_a.json:exact_baselines`.

## A7. Sensibilidad a perturbaciones: precisión objetivo

Perturbamos los coilsets de referencia de **24 instancias fixed** de la validación propia (8 por
estrato) y evaluamos con DESC (264 evaluaciones, 0 errores). Ruido gaussiano isótropo de desviación
σ en cada uno de los 45 coeficientes por bobina (m, con R = 1 m); el desplazamiento RMS 3D de un
punto de la bobina es √24·σ. También ruido relativo en las corrientes (geometría intacta) y ruido
limitado a modos bajos (|n| ≤ 2) o altos (|n| ≥ 5) con el mismo desplazamiento que σ = 10⁻³.

| σ (m) | despl. RMS 3D | S mediano [p25, p75] | strict [IC 95 %] | cambio relativo mediano d_CC / d_CP / κ / ε |
|---|---|---|---|---|
| 1e−5 | 0.05 mm | 0.997 [0.996, 0.999] | 12/24 = 0.50 [0.31, 0.69] | 4.0e−4 / 2.3e−4 / 5.8e−4 / 9.2e−4 |
| 1e−4 | 0.49 mm | 0.980 [0.957, 0.988] | 0/24 [0, 0.14] | 4.9e−3 / 2.5e−3 / 4.3e−3 / 7.3e−3 |
| 3e−4 | 1.5 mm | 0.908 [0.790, 0.947] | 1/24 [0.01, 0.20] | 1.5e−2 / 7.3e−3 / 1.9e−2 / 2.0e−2 |
| 1e−3 | 4.9 mm | 0.539 [0.461, 0.640] | 0/24 | 5.0e−2 / 2.2e−2 / 0.11 / 0.11 |
| 3e−3 | 15 mm | 0.038 [0.013, 0.099] | 0/24 | 0.24 / 0.066 / 0.55 / 0.56 |
| 1e−2 | 49 mm | 0.000 | 0/24 | 0.70 / 0.38 / 7.9 / 4.9 |

| perturbación | S mediano | strict | cambio relativo mediano de ε (κ) |
|---|---|---|---|
| corrientes ±0.1 % | 1.000 | 0.79 | 1.2e−3 |
| corrientes ±1 % | 0.996 | 0.38 | 1.2e−2 |
| corrientes ±10 % | 0.796 | 0.08 | 0.23 |
| modos bajos (|n| ≤ 2), despl. 4.9 mm | 0.713 | 0.04 | ε 5.8e−2 (κ 1.4e−2) |
| modos altos (|n| ≥ 5), despl. 4.9 mm | 0.571 | 0.00 | ε 8.8e−2 (κ 0.13) |

![Sensibilidad](figures/fase1/a7_sensitivity.png)

**Precisión objetivo.**

- **Para el score suave** (S ≥ 0.9 en mediana) basta un error geométrico RMS de ~1.5 mm a R = 1 m
  (≈ 0.15 % de R; con a ≈ 0.10–0.14 m (p10–p90, mediana 0.106 m), ≈ 1–1.5 % de a) y corrientes relativas al ~1 %.
- **Para la factibilidad estricta, copiar la referencia con error es inviable**: con solo 0.05 mm
  de error RMS, la mitad de las instancias ya no es estricta, y con 0.5 mm ninguna. La referencia
  está exactamente en la frontera de las cuatro restricciones; cualquier ruido empuja alguna fuera
  con probabilidad ~1/2. ⇒ Un modelo debe **apuntar al interior** de la región factible con un
  margen mayor que su error: a ~1.5 mm de error, los cambios relativos típicos son del 1–2 %, así
  que hace falta un margen del orden del 2 % por métrica (en ε, κ y d_CC sobre todo).
- ε responde ~1:1 al ruido relativo en las corrientes, y la escala global no importa (§A3): conviene
  predecir corrientes **relativas** con precisión ≲ 0.1–1 %.
- A igual desplazamiento, los modos altos dañan κ ~10× más que los bajos y bajan más el score: el
  escalado espectral 1.2^q (que casi no pondera los modos altos, §A5) va en la dirección contraria.

## A8. Split de validación propio

`configs/splits/val_boundaries_v1.txt` (versionado): **690 fronteras** del train oficial, 5 % por
celda (N_FP, tiene filas fixed), elegidas por `sha256('coilgen-val-v1' + id)`. Disjunto por
frontera del train propio y del eval oficial (test).

| track | train propio | val | test (eval oficial) |
|---|---:|---:|---:|
| fixed_shape | 50,451 (5,808 fr.) | 2,755 (306 fr.) | 2,771 (309 fr.) |
| variable_shape | 147,742 (13,036 fr.) | 8,108 (689 fr.) | 8,058 (709 fr.) |

Estratos en val fixed: 982 / 849 / 924 (tight/medium/loose).

## Reproducir

```bash
uv run python scripts/fase1/build_caches.py --regcoil   # cachés en data/ + split (ya versionado)
uv run python scripts/fase1/eda_dataset.py              # A1–A5, A8 (≈3 min)
bash scripts/fase1/run_desc_chunks.sh 25               # A3 (gauge), A4 (punto medio), A6–A7 con DESC (≈1.5–2 h, bloques de 25; D-025)
uv run python scripts/fase1/desc_summary.py             # tablas y figuras de A6–A7
uv run pytest -m network tests/                         # recuentos del paper y split
```
