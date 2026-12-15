---
title: "Fase 1 — EDA del dataset y estudio de los resultados públicos"
subtitle: "Proyecto coilgen · benchmark CoilStellaration"
author: "Claude (Opus 5.5, subagente de la Fase 1) para Miguel Becerra"
date: "2026-12-02"
---

# Fase 1 — EDA del dataset y estudio de los resultados públicos

**Proyecto `coilgen` · benchmark CoilStellaration (Proxima Fusion, arXiv:2611.12689)**
Informe para Miguel Becerra · 2026-12-02 · Claude (Opus 5.5), subagente de la Fase 1.
Fuente versionada de este PDF: `docs/reports/01_fase1_informe.md`; se genera con
`uv run python scripts/fase1/build_report_pdf.py`.

> **Fe de erratas (2026-12-15, Fase 2).** (1) La rejilla del evaluador tiene **401** puntos por
> bobina y 161×161 en la superficie, no 200 y 80×80: en DESC, `LinearGrid(N=200)` son 2N + 1 nodos.
> Los efectos medidos no cambian, porque se midieron con el evaluador real. (2) Los 22 baselines del
> paper publican sus filas en otro orden dentro de cada frontera; al realinearlos, la correlación de
> fallos entre puros pasa de 0.34 a 0.38 y la unión de los 12 puros de 49.0 % a 48.7 % (igual que el
> mejor). El texto y las figuras ya están corregidos; ninguna conclusión cambia.

## Resumen ejecutivo

Esta fase tenía dos bloques. El **bloque A** estudia el dataset CoilStellaration: cómo se
construyen los tracks y estratos, qué convenciones usa, cómo son los objetivos, qué simetrías
tiene la representación, cuánta multimodalidad real hay, qué espectro tienen las bobinas, qué
puntúan los baselines triviales y qué precisión hace falta. El **bloque B** estudia los 71 envíos
públicos del leaderboard instancia a instancia para entender qué es difícil, para quién y por qué.

Lo más importante, en diez frases:

1. **Reconstruimos exactamente** los recuentos del paper (fixed 53,206 / 2,771; variable 155,850
   / 8,058) y resolvimos las tres discrepancias abiertas: el track variable «de más» y las filas
   sin estrato son 13,433 coilsets DESC **sin métricas**; las celdas vacías (3,7) y (5,8) tienen
   coilsets pero sin métricas; el requisito d_CC muestreado va de 0.10 a 0.70.
2. Los **objetivos del benchmark no son los requisitos muestreados** sino lo que alcanzó DESC, y el
   estrato *loose* está lleno de **objetivos degenerados** (en eval fixed, el 48 % de loose pide
   ε_max ≥ 50 %). Por eso unos círculos sin aprendizaje superan en strict a los 24 baselines del
   paper.
3. El dataset **ya es canónico en orden y orientación** de bobinas; el origen del parámetro `t`
   no lo es, pero **desplazarlo no es inocuo para el evaluador** (muestrea 401 puntos fijos: κ_max
   cambia hasta un 0.8 % y basta para perder la factibilidad estricta). **Decisión: no
   canonicalizar (A3 descartada como palanca principal).**
4. La **multimodalidad es real**: dos soluciones de la misma frontera con requisitos casi iguales
   difieren en mediana 0.59 radios menores.
5. El espectro de las bobinas cae un factor ~1.7 por modo: el escalado 1.2<sup>q</sup> de los baselines es
   mucho más plano que los datos.
6. **Nada trivial funciona** (círculos, coilset medio, vecino más próximo, arranque REGCOIL: S̄ ≤
   0.12, cero aciertos estrictos en tight/medium) y **promediar dos soluciones válidas casi nunca da
   otra válida** (1 de 60 estricta). La **sensibilidad** muestra que el score suave tolera ~1.5 mm
   de error a R = 1 m, pero la factibilidad estricta se pierde con 0.05–0.5 mm: hay que apuntar
   *dentro* de la región factible con ~2 % de margen, no a la referencia.
7. **Para los optimizadores no hay núcleo duro**: toda instancia fixed la resuelve algún envío.
   El núcleo duro es **de los modelos puros**: el 51 % de las instancias fixed no lo resuelve
   ningún modelo de un solo pase.
8. La dificultad para un modelo puro la explica casi por completo **el objetivo de error de campo**
   (Spearman 0.79) y, en segundo plano, d_CP y la longitud de escala del gradiente de B de la
   frontera. Los estratos reflejan bien la dificultad *para puros* y mal *para optimizadores*.
9. Los modelos puros **fallan en las mismas instancias** (correlación de fallos 0.38 frente a 0.09
   con los híbridos): la unión de los 12 puros resuelve el 48.7 %, lo mismo que el mejor. Cuando
   el mejor puro falla, ε está de mediana un 59 % por encima del objetivo; solo el 8 % de sus
   fallos están a menos del 10 %. **Falta un orden de magnitud de precisión de campo, no un margen.**
10. Lo que **nadie ha probado en un modelo puro** y priorizamos para las Fases 5–6: modelado
    multimodal (A5), reetiquetado *hindsight* y datos extra (A4) y parametrizaciones con sesgo
    físico (A6), sobre la base de la pérdida física diferenciable (A1–A2) que ya usan los mejores
    puros.

## 1. Introducción

### 1.1 El problema: stage 2 del diseño de un stellarator

Un stellarator confina el plasma con un campo magnético tridimensional creado casi enteramente
por bobinas externas. El diseño se hace en dos etapas. En la **etapa 1** se elige la forma de la
última superficie de flujo del plasma (la *frontera*) optimizando propiedades de confinamiento
(aquí, cuasi-isodinamicidad, QI). En la **etapa 2** hay que encontrar bobinas cuyo campo de vacío
haga que esa frontera sea una superficie magnética: que el campo sea **tangente** a ella,
B·n = 0. El error se mide con ε = |B·n|/|B| sobre la frontera; por debajo de ~1 % es bueno.

Además del campo hay restricciones de ingeniería: distancia mínima bobina–plasma d_CP (sitio para
el manto y la vasija), distancia mínima bobina–bobina d_CC (montaje, fuerzas), y curvatura máxima
κ (los superconductores no se doblan arbitrariamente). Todas se normalizan con el radio menor a.
El problema es **no lineal y no único**: muchas configuraciones de bobinas dan casi el mismo campo.

### 1.2 El benchmark

Cada instancia es (frontera, requisitos r = (d_CC, d_CP, κ_max, ε_max), N_C, N_FP). Hay que
devolver, **en un único forward pass de un `model.onnx`**, las N_C bobinas únicas de medio
periodo, cada una como una curva de Fourier en x, y, z de orden 7 más una corriente. Los
requisitos son las métricas que consiguió un coilset de referencia optimizado con DESC, así que
cada instancia es factible por construcción. La puntuación de una instancia es

S = (s_dCC · s_dCP · s_κ · s_ε)^(1/4),  s_i = exp(−v_i/α_i),  α = (0.1, 0.1, 0.1, 0.25),

con v_i la violación relativa (0 si se cumple). Es *strictly feasible* si todas las v_i ≤ 10⁻³.
Hay dos tracks (fixed: N_FP = 3, N_C = 5; variable: N_FP 2–5, N_C 4–8) y tres estratos (terciles
del error de campo de la referencia: tight, medium, loose).

### 1.3 La decisión D-018 y el objetivo de esta fase

El leaderboard se ha llenado de **híbridos**: grafos ONNX que contienen un optimizador
(Levenberg–Marquardt, Lagrangiano aumentado) y llegan al 100 % strict. Miguel decidió ignorar el
ranking y perseguir el **Track A**: un modelo de un solo pase, sin física en el grafo, que responda
a la pregunta del paper (¿puede una red sustituir la optimización?). Lo mejor público de ese tipo
ronda 0.45–0.49 strict en fixed y ~0.1 en tight.

El objetivo de la Fase 1 es construir la base de conocimiento para atacar eso: conocer el dataset
mejor que nadie fuera de Proxima, medir qué es «gratis», qué precisión hace falta y dónde y por
qué fallan los modelos puros actuales.

## 2. Datos y método

**Qué se cargó.** El subset `results` (266,549 filas × 179 columnas; métricas DESC y REGCOIL ya
calculadas), `coilsets` (443,890 coilsets en JSON, 2.3 GB), `requirements`, las fronteras de
ConStellaration (`default`) y los resultados públicos del leaderboard (71 envíos: parquet por
instancia, JSON de resumen y el propio ONNX, ~3 GB). Nunca se tocó `metrics` (213 GB). Las
revisiones de Hugging Face están fijadas en `configs/data.yaml`.

**Cómo.** Se escribió el paquete `coilgen.data`: lectura por columnas con `pyarrow` (≈200 MB en
RAM para todo `results`), decodificación única de los coilsets a matrices `.npy` mapeadas en
memoria (`data/coilsets/`), reconstrucción de tracks/estratos con la misma regla que upstream y un
split de validación propio. `coilgen.analysis` contiene el score vectorizado (paridad exacta con
upstream, testada), geometría de curvas de Fourier en NumPy (testada contra DESC), acceso a los
resultados públicos, inspección de grafos ONNX y un ejecutor reanudable de evaluaciones DESC.

**Verificaciones.** (i) Recuentos idénticos al paper. (ii) Estratos reconstruidos al 100 %.
(iii) Score propio = score de upstream a 10⁻¹² en 200 casos aleatorios. (iv) Imágenes por simetría
de stellarator idénticas a las de DESC. (v) Alineación exacta instancia ↔ fila de los resultados
públicos (§5.1). (vi) Con DESC, el coilset de referencia reproduce sus objetivos (S = 1) y las
transformaciones de permutación, orientación y escala de corriente dejan las métricas iguales a
10⁻¹⁵.

**Evaluación DESC en local** (PC Ryzen): ~100 s la primera evaluación de cada proceso (JIT),
luego ~4–6 s en fixed_shape y hasta ~30 s en las formas grandes (N_FP = 5, N_C = 7); la memoria
crece con cada evaluación (picos de 2.7–5.1 GB), por eso se evaluó en bloques de 25 en procesos
nuevos (D-025): 699 evaluaciones, 1.8 h de cómputo DESC, 0 errores. Los experimentos
con DESC usan **solo nuestro split de validación** (el eval oficial queda como test).

## 3. Cómo leer las figuras

Todas las figuras están en `docs/reports/figures/fase1/` y se regeneran con los scripts de §9.
Colores: en los estratos, azul oscuro = tight, medio = medium, claro = loose; en las familias de
métodos, azules = puros, naranjas/rojos = optimizadores.

## 4. Resultados del bloque A (dataset)

### 4.1 Recuentos, tracks y estratos

| | train | eval |
|---|---:|---:|
| muestras (frontera × requisitos) | 253,250 | 13,299 |
| `fixed_shape` | **53,206** | **2,771** |
| `variable_shape` | **155,850** | **8,058** |

Una *muestra* es un par (frontera, requisitos muestreados); hay 14,496 fronteras y ~18 muestras
por frontera. Todas tienen un coilset REGCOIL (el arranque barato); 177,341 tienen además el
coilset DESC optimizado, pero solo 163,908 tienen **métricas** DESC. Esa diferencia, 13,433
coilsets DESC sin métricas, explica las dos discrepancias que teníamos abiertas:

- La columna `benchmark/variable_shape_track` marca *todos* los coilsets DESC (168,576 / 8,765),
  pero el benchmark necesita además el estrato, que se calcula con el error de campo medio: sin
  métricas no hay estrato. Quitándolos salen los 155,850 / 8,058 del paper. La hipótesis previa
  (filtro de calidad `meets_relative_error_thresholds`) era falsa: daría 131,849 / 6,862.
- Las celdas «vacías» (N_FP, N_C) = (3,7) y (5,8) tienen 10,463 y 2,701 coilsets DESC, todos sin
  métricas; (3,8) no tiene ninguno.

Los estratos son terciles calculados sobre **todo** el dataset con métricas (no sobre el eval):
umbrales 0.3064 % y 1.2538 % de ε medio; 54,636 filas cada uno. En el eval fixed quedan 884 / 861 /
1,026. La retención DESC cae con N_FP: 99 % (2), 86 % (3), 52 % (4), 36 % (5).

### 4.2 Convenciones

Coeficientes de cada componente cartesiana en el orden de DESC `[sin 7 … sin 1, const, cos 1 …
cos 7]` (15 números); 45 por bobina más la corriente. Los coilsets REGCOIL llegan a orden 10. La
simetría de stellarator se aplica reflejando por el plano φ = π/N_FP y por z = 0, en orden inverso
y con corriente −I (comprobado contra DESC). La frontera usa R = Σ r_cos cos(mθ − N_FP nφ),
Z = Σ z_sin sin(mθ − N_FP nφ), con matrices 5×9 y R0 = 1 m. Las corrientes están escaladas para
que el campo medio en el eje sea ≈ 1 T (mediana medida 0.994 T).

### 4.3 Objetivos: qué se pide realmente

Lo que puntúa no es el requisito muestreado sino lo que alcanzó DESC. DESC cumple el requisito
muestreado solo en el 35 % (d_CC), 55 % (d_CP) y 14 % (κ) de los casos, aunque el cociente
alcanzado/muestreado tiene mediana ≈ 1.

![Distribución de los objetivos por estrato (variable_shape, train + eval). El estrato loose (azul claro) concentra los ε grandes y también d_CP diminutos.](figures/fase1/a2_targets_by_stratum.png)

**Qué significa:** el estrato *loose* no es «un poco más fácil»: contiene referencias que son
coilsets malos. En el eval fixed, del estrato loose el 94 % pide ε ≥ 10 %, el **48 % pide
ε ≥ 50 %**, el 38 % d_CP < 0.05 a (bobinas casi tocando el plasma) y el 18 % a·κ ≥ 10 (el máximo
del dataset es 1.4·10⁸: un quiebro). En tight y medium casi no hay casos así. Satisfacer esos
objetivos es trivial para cualquier coilset razonable; por eso los círculos puntúan.

![Correlaciones de Spearman entre objetivos, forma (N_FP, N_C) y descriptores de la frontera.](figures/fase1/a2_spearman.png)

**Qué significa:** el error de campo que consigue la referencia sube cuando las bobinas están más
lejos del plasma (log ε ↔ d_CP: −0.65) y cuando la frontera tiene una longitud de escala del
gradiente de B corta (log ε ↔ L∇B: −0.54). Es la física de Kappel–Landreman: fronteras con
gradientes fuertes exigen bobinas cercanas. N_C casi no correlaciona con nada; N_FP sí con d_CP.

### 4.4 Simetrías gauge (pregunta A3)

Una misma geometría admite muchas representaciones: el orden de las bobinas, el punto de la curva
donde empieza `t`, el sentido de recorrido (con el signo de la corriente) y la escala global de las
corrientes. Si el dataset las mezclara, una regresión vería «ruido» que no es tal.

![Izquierda: ángulo poloidal del punto r(0) de cada bobina; centro: posición toroidal del centroide dentro del medio periodo; derecha: dispersión de las corrientes dentro de cada coilset.](figures/fase1/a3_gauge.png)

| Pregunta | Respuesta |
|---|---|
| ¿Orden canónico (φ creciente)? | **Sí**: 99.0 % de los coilsets |
| ¿Orientación consistente? | **Sí**: 98.8 % de las bobinas; 94.1 % de los coilsets uniformes |
| ¿Origen de `t` consistente? | **No** entre coilsets (desviación 57°, heredada de REGCOIL); sí dentro de cada coilset (10°) |
| ¿Corrientes iguales? | **No**: 0.4 %; dispersión mediana 3.8 % |
| ¿Escala global de corriente irrelevante para el evaluador? | **Sí, exacta** (DESC, ×2: cambios 10⁻¹⁵) |
| ¿Permutación y orientación son simetrías del evaluador? | **Sí, exactas** |
| ¿Desplazar `t` es simetría del evaluador? | **No**: κ_max cambia hasta 0.79 %, d_CC 0.17 % |

**El hallazgo sutil.** El evaluador calcula κ_max y las distancias mínimas en 401 puntos fijos
del parámetro `t`. DESC optimizó la referencia con esos mismos puntos, así que la referencia está
«ajustada a la rejilla»: entre muestras la curvatura real puede ser mayor. Si se reproduce la
misma curva pero desplazando el origen de `t`, los puntos de muestreo caen en otro sitio y κ_max
sube; en 1 de 3 casos probados basta para perder la factibilidad estricta (tolerancia 10⁻³).
**Consecuencia:** canonicalizar los objetivos cambiaría sus métricas, y un modelo que «acierte la
curva» pero no su parametrización puede fallar el strict. Además, un prototipo de canonicalización
aumentó la distancia en coeficientes entre soluciones de la misma frontera (×1.12). **Decisión
D-021: no canonicalizar**; mantener la representación del dataset (ya canónica en orden y
orientación) y evaluar κ/distancias del modelo en la misma rejilla de 401 puntos.

### 4.5 Multimodalidad real

![Distancia geométrica (Chamfer, en radios menores) entre coilsets de la misma frontera frente a la distancia entre sus requisitos. Banda naranja: pares de fronteras distintas.](figures/fase1/a4_multimodality.png)

Para 1,539 pares de coilsets de la misma frontera (fixed), la distancia geométrica media entre
bobinas emparejadas es de **0.75 a** en mediana; con requisitos casi iguales, **0.59 a**; entre
fronteras distintas, 1.68 a. La correlación entre distancia de requisitos y de bobinas es solo 0.44.
**Qué significa:** la no unicidad es física, no solo de representación. Para requisitos muy
parecidos hay soluciones muy distintas. Una regresión con MSE aprende la media de esas soluciones,
que no tiene por qué ser una solución.

**Experimento del punto medio (DESC).** Para 30 fronteras del split de validación tomamos el par de
soluciones DESC con requisitos **casi idénticos** (distancia estandarizada mediana 0.014) y evaluamos
con DESC la media de sus coeficientes y corrientes contra los objetivos de cada una (60
evaluaciones). Resultado: S̄ = 0.30 (mediana 0.18) y **solo 1 de 60** estrictamente factible
(IC 95 % Wilson: 0.3–9 %). La media viola la curvatura en el 70 % de los casos, d_CC en el 68 % y
ε en el 62 %. **Promediar dos soluciones válidas casi nunca da una solución válida**, que es
exactamente lo que hace una regresión con MSE cuando hay varios modos. Matiz honesto: parte del
daño viene de que las dos curvas no comparten parametrización (el origen de `t` no es canónico,
§4.4); pero esa es justamente la situación a la que se enfrenta una regresión sobre este dataset.

### 4.6 Espectro de Fourier y escalado 1.2<sup>q</sup>

![Amplitud mediana por modo de Fourier de las bobinas (izquierda) y de las fronteras (derecha), con la ley 1.2<sup>−n</sup> que asume el escalado de los baselines.](figures/fase1/a5_spectrum.png)

La amplitud de las bobinas DESC cae ~1.7× por modo (de 0.45 m en n = 1 a 0.016 m en n = 7). El
escalado espectral de los baselines multiplica el modo n por 1.2<sup>n</sup> antes del MSE: es mucho más
plano que los datos, así que el MSE sigue dominado por los modos bajos. Eso está bien para la
forma global pero mal para la curvatura, que pesa los modos como n². DESC añade alta frecuencia
respecto al arranque REGCOIL (≈5× en n = 7). Las fronteras caen ~3.5× por modo.

### 4.7 Escalera de baselines triviales

La «escalera trivial» responde a: ¿cuánto score se obtiene sin aprender nada útil? Evaluamos con
DESC 120 instancias de **nuestro split de validación** (60 fixed y 60 variable sin la celda 3×5;
20 por estrato) con tres baselines: **círculos** planos de radio 0.3 R0 (réplica exacta del envío
público), el **coilset medio** de la celda (N_FP, N_C) del train, y el **vecino más próximo** (el
coilset de entrenamiento cuya frontera y requisitos más se parecen). Añadimos dos peldaños que no
necesitan DESC porque sus coilsets están en la misma frontera: el **arranque REGCOIL** de la propia
muestra y la solución DESC de la **misma frontera** con los requisitos más parecidos (esta usa la
frontera verdadera, así que es un «oráculo débil», no un baseline legítimo).

| peldaño | fixed S̄ [IC 95 %] | fixed strict | variable S̄ | variable strict |
|---|---|---|---|---|
| círculos | 0.045 [0.012, 0.090] | 0/60 | 0.111 [0.049, 0.188] | 5/60 |
| coilset medio | 0.023 [0.000, 0.061] | 1/60 | 0.086 [0.029, 0.154] | 3/60 |
| vecino más próximo | 0.062 [0.025, 0.110] | 1/60 | 0.120 [0.059, 0.191] | 2/60 |
| REGCOIL (misma muestra) | 0.039 [0.009, 0.080] | 1/60 | 0.039 [0.009, 0.079] | 1/60 |
| misma frontera, requisitos cercanos | 0.495 [0.418, 0.576] | 4/60 | 0.396 [0.319, 0.482] | 2/60 |

![Escalera trivial: S medio por estrato (barras) y factibilidad estricta global (rombos) de cada peldaño, en el split de validación propio.](figures/fase1/a6_ladder.png)

**Qué significa.** (1) Nada trivial pasa de S̄ ≈ 0.12, y lo poco que acierta está en loose: en
tight y medium, cero aciertos estrictos en los cuatro primeros peldaños. Cualquier modelo que
presumamos debe superar claramente esta línea **en tight y medium**. (2) El coilset medio es el
peor (violación mediana de ε 27 y de d_CP 0.99: sus bobinas cortan el plasma): es la demostración
directa de que **promediar soluciones no da una solución**. (3) El vecino más próximo falla sobre
todo ε (violación mediana 4.7): la forma de la frontera manda y copiar bobinas de otra frontera no
sirve. (4) Lo más revelador: incluso con la frontera verdadera y una solución optimizada para
requisitos parecidos, el strict es solo del 3–7 % (7.6 % en todo el train fixed; el oráculo que
escoge la mejor hermana llega al 28.5 %). **La factibilidad estricta exige dominar a la referencia en
las cuatro métricas a la vez**; acercarse no basta. Con n = 20 por estrato las incertidumbres son
grandes (por eso damos intervalos); las conclusiones cualitativas son robustas. Nota: los círculos
dan 0/60 strict en nuestro fixed frente al 6.6 % del eval oficial (IC 95 % de 0/60: 0–6 %):
compatible con el muestreo.

### 4.8 Sensibilidad: qué precisión necesita un modelo

¿Con qué precisión tiene que acertar un modelo? Para responderlo tomamos los coilsets de
referencia de 24 instancias fixed de la validación (8 por estrato), les añadimos ruido y medimos con
DESC cuánto cae el score (264 evaluaciones). El ruido se añade a los 45 coeficientes de cada bobina
con desviación σ; eso desplaza cada punto de la bobina, en media cuadrática, √24·σ (con R = 1 m,
σ = 10⁻⁴ m ≈ medio milímetro de desplazamiento).

![Izquierda: S mediano, p10 y fracción estricta frente al desplazamiento RMS de las bobinas. Centro: cambio relativo mediano de cada métrica (la línea de puntos es la tolerancia estricta, 10⁻³). Derecha: ruido solo en las corrientes.](figures/fase1/a7_sensitivity.png)

| desplazamiento RMS | S mediano | strict (de 24) | cambio relativo típico de las métricas |
|---|---|---|---|
| 0.05 mm | 0.997 | 12 (50 %) | 2–9 · 10⁻⁴ |
| 0.5 mm | 0.980 | 0 | 2.5–7 · 10⁻³ |
| 1.5 mm | 0.908 | 1 | 0.7–2 % |
| 4.9 mm | 0.539 | 0 | 2–11 % |
| 15 mm | 0.038 | 0 | 7–56 % |

**Qué significa.**

1. **Score suave:** para S ≈ 0.9 basta un error de ~1.5 mm en una máquina de 1 m de radio mayor
   (≈ 1.4 % del radio menor típico, a ≈ 0.11 m). Exigente pero no absurdo para una red.
2. **Factibilidad estricta: copiar la referencia no funciona.** Con un error de solo 0.05 mm la
   mitad de las instancias ya deja de ser estricta, y con 0.5 mm ninguna. La razón es geométrica: la
   referencia está *exactamente* en el borde de las cuatro restricciones (los objetivos son sus
   propias métricas), así que cualquier error la saca por algún lado con probabilidad ~1/2 por
   métrica. Un modelo que quiera ser estricto debe **apuntar hacia dentro** de la región factible,
   con un margen mayor que su error típico: con ~1.5 mm de error, un margen de ~2 % por métrica.
   Esto justifica cuantitativamente el margen de la pérdida física (A2) y explica por qué los
   modelos puros que «imitan» a la referencia rozan el 0 % en tight.
3. **Corrientes:** ε cambia ~1:1 con el ruido relativo de las corrientes (1 % de ruido → ε ±1.2 %,
   strict 38 %). La escala global no importa (§4.4): basta predecir bien las corrientes relativas.
4. **Modos altos:** con el mismo desplazamiento, el ruido en |n| ≥ 5 cambia κ un 13 % frente al
   1.4 % del ruido en |n| ≤ 2 (S 0.57 frente a 0.71). Los modos altos tienen poca amplitud (§4.6)
   pero mucha influencia en la curvatura: una pérdida que los ignore (como el MSE con escalado 1.2<sup>q</sup>)
   produce curvaturas fuera de objetivo.

Con 24 instancias por nivel, las fracciones estrictas tienen intervalos amplios (p. ej. 12/24 →
IC 95 % 31–69 %); los órdenes de magnitud son robustos.

### 4.9 Split de validación propio

690 fronteras del train oficial (5 % por celda N_FP × «tiene filas fixed»), elegidas por hash
SHA-256 con sal fija; fichero versionado `configs/splits/val_boundaries_v1.txt`. Fixed: 2,755
filas de 306 fronteras (982 / 849 / 924 por estrato); variable: 8,108 filas de 689 fronteras. Es
disjunto por frontera del train propio y del eval oficial, como el split oficial.

## 5. Resultados del bloque B (71 envíos públicos)

### 5.1 Método

Cada envío publica, por instancia del eval, el score, la factibilidad estricta, las 4 violaciones y
el tiempo. Como no hay id de fila, **reconstruimos el orden del evaluador** y lo verificamos de
tres formas (secuencia idéntica en los 71 envíos, nº de bobinas en variable, y un cociente de
distancias del baseline de círculos constante a 10⁻¹⁵ dentro de cada frontera). Para clasificar los
métodos leímos la ficha de cada repo **en el commit enviado** y, además, inspeccionamos el ONNX:
número de nodos, bucles `Loop`, ramas `If` y tablas grandes embebidas. Un MLP tiene 80–600 nodos;
un optimizador en el grafo, decenas o cientos de miles.

### 5.2 Tabla de enfoques (con procedencia)

Mejor envío de cada repo y familia en fixed_shape (strict global y en tight), mejor strict en variable, tiempo medio por instancia en el evaluador (ms, redondeado), máximos de `Loop` y nodos del ONNX y tipo de verificación.

| Modelo (repo HF)                               |   Envíos | Familia                       | puro   |   strict fixed |   strict tight | strict variable   |   t (ms) | Loop/nodos   | Verificado   |
|:-----------------------------------------------|---------:|:------------------------------|:-------|---------------:|---------------:|:------------------|---------:|:-------------|:-------------|
| `petro-popov/mlp-v1`                           |        1 | puro supervisado              | sí     |          0.025 |          0     | —                 |        0 | 0/125        | ficha+ONNX    |
| `mart1401/pinn-resmlp-coilstellaration`        |        2 | puro supervisado              | sí     |          0.047 |          0     | —                 |        0 | 0/192        | ficha+ONNX    |
| `proxima-fusion/models`                        |       24 | baselines del paper (MSE)     | sí     |          0.051 |          0     | 0.032             |        2 | 0/564        | paper+ONNX    |
| `phanerozoic/circle-baseline`                  |        1 | círculos (sin aprendizaje)    | sí     |          0.066 |          0     | 0.052             |        0 | 0/44         | ficha+ONNX    |
| `phanerozoic/circle-baseline`                  |        1 | heurística geométrica         | no     |          0.165 |          0     | 0.119             |       35 | 0/235        | ficha+ONNX    |
| `petro-popov/direct-phys-resmlp`               |        1 | puro + pérdida física         | sí     |          0.223 |          0     | —                 |        0 | 0/230        | ficha+ONNX    |
| `phanerozoic/coil-optimizer`                   |        1 | optimizador desenrollado      | no     |          0.469 |          0.17  | —                 |     2980 | 0/14,511     | ficha+ONNX    |
| `phanerozoic/direct`                           |        4 | puro + pérdida física         | sí     |          0.487 |          0.119 | 0.446             |        1 | 0/97         | ONNX         |
| `mart1401/pinn-resmlp-coilstellaration`        |        1 | optimizador (Loop)            | no     |          0.527 |          0.502 | —                 |      831 | 3/2,094      | ficha+ONNX    |
| `Oursdesvosges/phys-resnet-loopfree-universal` |        2 | física desenrollada           | no     |          0.711 |          0.463 | 0.694             |      622 | 0/67,022     | ficha+ONNX    |
| `phanerozoic/direct`                           |        5 | corrector (física, sin bucle) | no     |          0.786 |          0.639 | 0.781             |      645 | 0/36,524     | ONNX         |
| `Oursdesvosges/phys-resnet-lm-universal`       |        2 | optimizador (Loop)            | no     |          0.882 |          0.805 | 0.862             |      621 | 4/53,159     | ficha+ONNX    |
| `Oursdesvosges/phys-resnet-loopfree-fixed`     |        3 | física desenrollada           | no     |          0.9   |          0.846 | —                 |     1143 | 0/117,309    | ficha+ONNX    |
| `Carbon787/flow-lm-two-start`                  |        1 | generativo + optimizador      | no     |          0.917 |          0.993 | —                 |     1905 | 10/7,797     | ficha+ONNX    |
| `Carbon787/flow-lm-retry-2`                    |        1 | generativo + optimizador      | no     |          0.928 |          0.997 | —                 |     2247 | 15/12,690    | ficha+ONNX    |
| `Carbon787/flow-lm-retry-3`                    |        1 | generativo + optimizador      | no     |          0.933 |          0.998 | —                 |     2597 | 20/15,472    | ficha+ONNX    |
| `phanerozoic/coil-optimizer`                   |        3 | optimizador (Loop)            | no     |          0.936 |          0.923 | 0.912             |      544 | 34/466,468   | ONNX         |
| `Oursdesvosges/phys-resnet-lm-fixed`           |        4 | optimizador (Loop)            | no     |          0.958 |          0.941 | —                 |     1518 | 2/106,686    | ficha+ONNX    |
| `wolfoftizirane/screened-projection`           |        1 | optimizador (Loop)            | no     |          0.974 |          0.989 | 0.947             |      385 | 340/346,599  | ficha+ONNX    |
| `phanerozoic/coil-optimizer`                   |        3 | optimizador + retrieval       | no     |          0.976 |          0.971 | —                 |     3442 | 4/86,480     | ficha+ONNX    |
| `wolfoftizirane/resmlp-lm-fixed`               |        1 | optimizador (Loop)            | no     |          0.989 |          0.975 | —                 |     1149 | 3/21,489     | ficha+ONNX    |
| `Oursdesvosges/coil-optimizer`                 |        2 | optimizador + retrieval       | no     |          0.989 |          0.994 | 0.924             |     1919 | 51/447,355   | ficha+ONNX    |
| `a-hernandez/net-lm`                           |        5 | optimizador (Loop)            | no     |          0.997 |          0.999 | 0.996             |      583 | 180/108,326  | ficha+ONNX    |
| `wolfoftizirane/resmlp-lm-repair-fixed`        |        1 | optimizador (Loop)            | no     |          1     |          1     | —                 |     1600 | 5/10,123     | ficha+ONNX    |

Detalles de procedencia: los **baselines del paper sí están** en los resultados (24 envíos, 8 tipos ×
3 semillas); la ficha de `phanerozoic/coilstellaration-direct` solo existe en su último commit (la
pureza de las revisiones antiguas está verificada por el ONNX, la receta no); `corrected*.onnx` no
tiene bucles pero evalúa error de campo dentro del grafo; los modelos «loopfree» de Oursdesvosges
desenrollan 6–20 pasos de optimización (hasta 117,309 nodos); el retrieval está verificado por una
tabla `(53206, 225)` = todos los coilsets fixed del train en el grafo. La tabla completa, con
fuentes, está en `docs/reports/01b_public_results.md`.

### 5.3 Dificultad real por instancia

![Izquierda y centro: fracción de los paneles puro e híbrido que resuelve cada instancia, por estrato. Derecha: tasa media de resolución frente al objetivo de error de campo.](figures/fase1/b1_difficulty_fixed_shape.png)

En fixed, **toda instancia la resuelve algún envío** (en variable quedan 13 de 8,058). Los
modelos puros resuelven de media el 21 % de las loose, 3 % de las medium y 1 % de las tight; al
menos un puro resuelve el 93 % / 34 % / 12 %. Los híbridos: 89 % / 81 % / 79 %. **Qué significa:**
para un optimizador, tight no es mucho más difícil que loose; para una red, es casi imposible. La
dificultad pura la predice el objetivo ε (Spearman 0.79; una regresión logística con objetivos y
descriptores de frontera alcanza AUC 0.94 frente a 0.87 del estrato solo). En variable, N_FP y N_C
no cambian la dificultad.

### 5.4 Taxonomía de fallos

![Fracción de los fallos en que cada métrica está violada (izquierda) y es la dominante (derecha), por familia de método (fixed).](figures/fase1/b2_failures_fixed_shape.png)

Los modelos puros fallan sobre todo ε (89–95 % de sus fallos). Los baselines del paper además
violan d_CC (64 %); la pérdida física lo arregla (18 %) pero no ε. Los optimizadores fallan poco y
por márgenes geométricos. Los círculos fallan d_CP (98 %) y ε.

![Correlación de los fallos entre modelos (φ). Bloques: familias.](figures/fase1/b3_failure_corr_fixed.png)

Los modelos puros fallan **en las mismas instancias** (φ = 0.38 entre puros, 0.09 entre puros e
híbridos).

### 5.5 Hueco puro–híbrido

![Izquierda: distribución de las violaciones del mejor modelo puro en las instancias que falla. Derecha: oráculo «elegir el mejor de los K mejores puros».](figures/fase1/b4_gap_fixed.png)

El 24 % de las instancias fixed (55 % tight, 41 % medium) las resuelve al menos el 80 % del panel
híbrido y **ningún** puro. En ellas el mejor puro viola ε en el 92 % de los casos. De todos sus
fallos, el 62 % es *solo* ε; la violación mediana de ε al fallar es 0.59 y solo el 8 % está a menos
del 10 % del objetivo. Y el oráculo best-of-K entre los 12 puros no mejora nada (48.7 %).
**Qué significa:** no basta con añadir margen ni con combinar los modelos puros existentes; hace
falta que la red prediga el campo un orden de magnitud mejor, o que proponga soluciones
*diferentes* a las de los modelos actuales.

### 5.6 Calidad–coste

![Strict frente a tiempo de inferencia, con el frente de Pareto (izquierda: fixed; centro: variable) y evolución temporal del mejor envío puro e híbrido (derecha).](figures/fase1/b5_quality_cost.png)

Por debajo de 1 ms el techo es 0.49 strict (fixed); entre 0.5 ms y 60 ms no hay ningún envío; a
partir de ~0.4 s los optimizadores rozan el 100 %. El mejor puro no mejora desde el 2026-11-12.

### 5.7 Robustez del ranking

![Top-10 fixed con intervalos de confianza del 95 % (bootstrap por fronteras) y probabilidad de ser primero.](figures/fase1/b6_ranking_bootstrap.png)

Los puestos 1 (1.000) y 2 (0.997) son robustos; del 3 al 10 los intervalos se solapan. Los rankings
por strict y por media se parecen (Kendall τ = 0.90), y quitar loose apenas cambia el orden global
(τ = 0.89), pero sí cambia la lectura de los modelos débiles: sin loose, los círculos sacan 0.000 y
el mejor baseline del paper 0.003.

### 5.8 Técnicas de los mejores puros y lo no probado

| Técnica | Quién | Resultado (fixed) |
|---|---|---|
| MSE en coeficientes (escalado 1.2<sup>q</sup>) | paper, `petro-popov/mlp-v1`, `mart1401` | strict ≤ 0.05 |
| MSE de arranque + pérdida física diferenciable (hinge log1p(v/α), margen 5 %) + *mixup* de fronteras | `petro-popov/direct-phys-resmlp` | 0.22; tight 0 |
| Entrenamiento contra un modelo diferenciable de las 4 métricas + fronteras mezcladas, MLP residual ancho | `phanerozoic/direct` | **0.49**; tight 0.12 |

Nadie ha probado en un modelo puro: multimodalidad (A5), reetiquetado *hindsight* y datos extra
(A4), ni parametrizaciones con sesgo físico (A6).

## 6. Hallazgos importantes (numerados, con evidencia)

1. **Los recuentos del paper se reproducen exactamente** y las discrepancias tenían una causa
   única: 13,433 coilsets DESC sin métricas (sin estrato). *Evidencia:* §4.1,
   `tests/test_data_network.py`, `numbers_block_a.json:counts`.
2. **Los objetivos son lo alcanzado, no lo pedido**, y el estrato loose contiene objetivos
   degenerados (48 % con ε ≥ 50 % en eval fixed loose). *Evidencia:* §4.3,
   `numbers_block_a.json:degenerate_targets`.
3. **El benchmark no detecta bobinas que cortan el plasma**: el 61 % de las instancias fixed que el
   baseline de círculos «resuelve» con factibilidad estricta tienen la circunferencia atravesando
   la sección del plasma. *Evidencia:* `numbers_block_b.json:fixed_shape/circle_cuts_plasma`,
   `01b_public_results.md` §B3.
4. **Orden y orientación ya son canónicos; el origen de `t` no, y no es una simetría del
   evaluador** (κ_max hasta +0.79 % al desplazarlo). ⇒ A3 descartada (D-021). *Evidencia:* §4.4,
   `numbers_desc.json:gauge`.
5. **La no unicidad es real**: 0.59 a entre soluciones de la misma frontera con requisitos casi
   iguales. *Evidencia:* §4.5, figura de multimodalidad.
6. **Nada trivial funciona y promediar no es una solución**: escalera trivial S̄ ≤ 0.12 con cero
   aciertos estrictos en tight/medium; la media de dos soluciones con requisitos casi idénticos es
   estricta en 1 de 60 casos. *Evidencia:* §4.5, §4.7, `numbers_desc.json:ladder`, `:midpoint`.
7. **Precisión objetivo**: S ≈ 0.9 tolera ~1.5 mm de error RMS (R = 1 m), pero la factibilidad
   estricta desaparece con 0.05–0.5 mm porque la referencia está en el borde de las cuatro
   restricciones ⇒ margen de ~2 % por métrica; ε responde 1:1 a errores relativos de corriente; los
   modos altos dominan la curvatura. *Evidencia:* §4.8, `numbers_desc.json:sensitivity`.
8. **Para los optimizadores no hay núcleo duro; para los modelos puros, sí**: 51 % de las
   instancias fixed no las resuelve ningún puro; todas las resuelve algún híbrido. *Evidencia:* §5.3.
9. **La dificultad pura la marca el objetivo de campo** (Spearman 0.79; AUC 0.94 con objetivos y
   frontera, 0.87 con solo el estrato); N_FP y N_C no importan en variable. *Evidencia:* §5.3.
10. **Los modelos puros fallan en las mismas instancias y casi solo por ε** (φ 0.38; unión de 12 =
    el mejor; 62 % de los fallos del mejor puro son solo ε, violación mediana 0.59). *Evidencia:*
    §5.4–5.5.
11. **Hay un vacío entre 0.5 ms y 60 ms** en el frente calidad–coste, y el mejor puro no mejora desde
    el 12 de noviembre. *Evidencia:* §5.6.
12. **Los dos primeros puestos del ranking son robustos; del 3.º al 10.º no se distinguen.**
    *Evidencia:* §5.7.
13. **Nadie ha probado en un modelo puro** multimodalidad (A5), reetiquetado hindsight (A4) ni
    parametrizaciones con sesgo físico (A6). *Evidencia:* §5.8 y tabla de enfoques.

## 7. Implicaciones para las Fases 2–6 y el Track A

Las fases siguen el ROADMAP (v1.5); aquí, qué cambia o se concreta a la luz de esta fase.

**Fase 2 (baselines y harness).**

1. *Evaluación*: usar `coilgen.analysis.scoring` (paridad exacta) y el ejecutor DESC **por
   bloques de ~50 evaluaciones en procesos nuevos** (`scripts/fase1/run_desc_chunks.sh`): en este
   PC un proceso largo crece ~35 MB por evaluación y llega a ~4 GB tras 50 (BITACORA Entrada 8,
   D-025). Antes de diagnosticar una «parada», comprobar si el portátil se suspendió.
   En el cluster/Colab, lo mismo con *job arrays*.
2. *Conjuntos*: `dev-300` sale del split de validación propio (`configs/splits/val_boundaries_v1.txt`),
   estratificado por estrato **y** con instancias tight/medium sobrerrepresentadas: es donde se
   decide el Track A (loose casi no informa; la mitad de sus objetivos son degenerados).
3. *Línea base L3*: reproducir la receta pura más fuerte (`phanerozoic/coilstellaration-direct`,
   0.487 strict; MIT, con código de entrenamiento publicado) además de `petro-popov` y un baseline del
   paper. Los baselines del paper ya están evaluados en el leaderboard (24 envíos): sirven para
   validar nuestro harness contra números oficiales sin gastar envíos.
4. *Informar siempre por estrato y «sin loose»*, y el baseline de círculos como referencia mínima.

**Fase 4 (métricas diferenciables).**

5. Reproducir **exactamente la rejilla del evaluador** (401 puntos por bobina en posiciones fijas
   de `t`, superficie 161×161): κ_max y las distancias dependen de ella al nivel de 10⁻³ (§4.4).
6. d_CP **con signo** (dentro/fuera del plasma) en la pérdida: la métrica oficial es sin signo y en
   rejilla, y deja pasar bobinas que cortan el plasma (§5.3 y `01b_public_results.md` §B3).
7. La paridad de ε es lo más importante: es la métrica que decide el 90 % de los fallos puros.

**Fase 5 (Track A v1).** Base: pérdida física diferenciable con margen (A1+A2), como los mejores
puros. El objetivo operativo, medido, es **bajar la violación mediana de ε al fallar de ~0.6 a
< 0.1** en tight/medium; con eso el strict sube aunque no se cambie nada más. Además:

8. No canonicalizar (D-021); mantener la representación del dataset.
9. Escalado espectral: el de los datos (~1.7×/modo), no 1.2×, si se usa MSE; o pérdida geométrica.
10. **A4** (prioridad 2 dentro de la fase 5): reetiquetado *hindsight* r = g(c) de los 266,549
    coilsets REGCOIL y de las salidas del propio modelo; recuperar los 13,433 coilsets DESC sin
    métricas (celdas (3,7) y (5,8)) calculándoles métricas en el cluster.
11. **A6** (prioridad 3): predecir un residuo sobre una plantilla geométrica que ya cumple d_CP
    (los círculos de *clearance*); medir antes el error de representación.

**Fase 6 (Track A v2).** **A5 es la apuesta principal** (D-022): la no unicidad es real (§4.5) y la
unión de los modelos puros actuales no aporta nada (§5.5), así que la diversidad debe salir de
*dentro* del modelo: K hipótesis con selector aprendido o un generativo condicional destilado a
pocos pasos. El oráculo best-of-K (puerta G4) debe hacerse con **nuestro** modelo, no con los
públicos. Carbon787 ya demostró que un *flow matching* condicional entrenado en 41,719 ejemplos
da buenas semillas, pero lo combinó con un optimizador: nadie ha medido qué da él solo.

**Decisión sobre A3.** Descartada como palanca (D-021): el dataset ya es canónico en lo que
importa, y lo que no lo es (origen de `t`) no es una simetría del evaluador.

**Priorización de técnicas no exploradas (D-022):** A1+A2 (base) → **A5** → **A4** → **A6**;
A3 descartada; A7 (retrieval) y A8 (refinamiento) quedan en Track B / trabajo futuro (D-018).

## 8. Limitaciones

- Los experimentos con DESC usan subconjuntos pequeños (120 instancias en la escalera, 24 en la
  sensibilidad, 30 pares en el punto medio; 699 evaluaciones DESC en total): son estimaciones con
  incertidumbre grande (damos IC de Wilson/bootstrap); sirven para órdenes de magnitud, no para
  decimales. Se ejecutaron por bloques de 25 en procesos nuevos (D-025) tras una interrupción de
  diez días (BITACORA Entrada 8); no hubo reducción de muestras respecto al diseño.
- La escalera usa nuestro split de validación; los números del leaderboard son del eval oficial.
  Para los círculos se pueden comparar ambos (§4.7).
- Las métricas REGCOIL guardadas en el dataset se usan tal cual: suponemos que las calculó el
  mismo código que las de DESC (es lo que indica upstream, pero no lo comprobamos con DESC).
- La clasificación de enfoques se basa en fichas (autodescripción) y en la estructura del grafo;
  no ejecutamos los ONNX. Las revisiones antiguas de `phanerozoic/direct` no tienen ficha.
- El análisis de multimodalidad usa una distancia geométrica (Chamfer) con bobinas emparejadas
  por posición toroidal; otras distancias podrían dar números distintos (la conclusión cualitativa
  es robusta: 0.59 a frente a 1.68 a).
- No se hicieron los notebooks 01–06 que listaba el ROADMAP: se sustituyeron por scripts
  reproducibles (D-020).

## 9. Cómo reproducir

```bash
uv sync --locked
uv run python scripts/fase1/build_caches.py --regcoil   # cachés en data/ (≈3 min)
uv run python scripts/fase1/eda_dataset.py              # bloque A sin DESC (≈3 min)
uv run python scripts/fase1/public_results.py           # bloque B (descarga 3 GB la 1.ª vez)
bash scripts/fase1/run_desc_chunks.sh 25               # DESC: gauge, escalera, punto medio,
                                                        # sensibilidad (≈1.5–2 h, bloques de 25)
uv run python scripts/fase1/desc_summary.py             # tablas y figuras DESC
uv run python scripts/fase1/build_report_pdf.py         # este PDF
uv run pytest tests/                                    # tests rápidos (CI)
uv run pytest -m network tests/                         # recuentos del paper (necesita datos)
```

Las cifras citadas están en `docs/reports/figures/fase1/numbers_block_a.json`,
`numbers_block_b.json` y `numbers_desc.json`.

## 10. Glosario

- **Frontera (boundary)**: superficie exterior del plasma, dada por coeficientes de Fourier r_cos, z_sin.
- **Stage 1 / stage 2**: optimizar la frontera / encontrar bobinas que la reproduzcan.
- **N_FP**: número de periodos de campo (la máquina se repite N_FP veces al dar la vuelta).
- **N_C**: bobinas únicas por medio periodo; el resto salen por simetría.
- **Simetría de stellarator**: simetría por reflexión que permite guardar solo medio periodo.
- **ε (error de campo normalizado)**: |B·n|/|B| en la frontera; ε_max es su máximo.
- **d_CC, d_CP**: distancias mínimas bobina–bobina y bobina–plasma, divididas por el radio menor a.
- **κ_max**: curvatura máxima de las bobinas (multiplicada por a).
- **Violación v_i**: exceso relativo sobre el objetivo; 0 si se cumple.
- **S**: score de una instancia, media geométrica de exp(−v_i/α_i).
- **Strict feasibility**: todas las v_i ≤ 10⁻³.
- **Estrato**: tercil del error de campo de la referencia (tight = el más exigente).
- **REGCOIL**: método lineal barato (corriente en una superficie de bobinado) usado como arranque.
- **DESC**: código de equilibrio y optimización diferenciable (JAX) usado para optimizar las
  bobinas de referencia y para evaluar las métricas.
- **Gauge**: cambio de representación que no cambia la geometría (orden, origen de t, sentido).
- **Multimodalidad**: existencia de varias soluciones distintas para el mismo problema.
- **Escalado espectral (ESS)**: multiplicar el modo n por 1.2<sup>n</sup> para normalizar los coeficientes.
- **Hindsight relabeling**: tomar un coilset cualquiera c, medir sus métricas g(c) y usar
  (frontera, g(c)) → c como un ejemplo de entrenamiento válido.
- **Track A / Track B (del proyecto)**: modelo puro de un solo pase / híbrido con física, iteración o
  datos embebidos en el grafo.
- **Pareto (calidad–coste)**: envíos que nadie supera a la vez en score y en tiempo.
- **Bootstrap por fronteras**: remuestrear fronteras (con todas sus instancias) para estimar
  intervalos de confianza respetando la correlación entre instancias de la misma frontera.
- **φ (coeficiente phi)**: correlación entre dos variables binarias (aquí, «falla/no falla»).
- **L∇B**: longitud de escala mínima del gradiente del campo en la frontera (métrica de ConStellaration).
