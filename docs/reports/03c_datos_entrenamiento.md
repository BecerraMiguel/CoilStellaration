# Datos de entrenamiento: qué tenemos y qué usamos

Documento de referencia del proyecto `coilgen`. Creado el 2026-12-21 a petición de Miguel; actualizado el 2026-12-22 tras la revisión independiente (búsqueda de puntas más fina y una cuarta comprobación). Todas las cifras salen de
`scripts/fase3/count_training_data.py`, que revisa **todas** las filas, sin muestrear. Los números exactos están en
`docs/reports/figures/fase3/numbers_training_data.json`.

## 1. Resumen

| | `variable_shape` | `fixed_shape` (incluido en `variable_shape`) |
|---|---|---|
| Ejemplos oficiales de entrenamiento | 155,850 | 53,206 |
| … nuestro train (95 %) | **147,742** | 50,451 |
| … nuestra validación (5 %) | 8,108 | 2,755 |
| Plasmas distintos en nuestro train | 13,036 | 5,808 |
| Degenerados en nuestro train | 21,050 (14.2 %) | 8,520 (16.9 %) |
| Bobinas de referencia dentro del plasma | 19,553 (13.2 %) | 7,977 (15.8 %) |
| Ejemplos de plasmas con punta | 490 (70 plasmas) | 173 (38 plasmas) |
| **Ejemplos físicamente correctos (los que usamos)** | **126,434** (11,704 plasmas) | **41,825** (4,900 plasmas) |
| … de ellos, con alguna bobina que no rodea el plasma (§4.4, decisión pendiente) | 1,257 | 345 |

**Decisiones de Miguel (2026-12-20/21):**

- **D-038.** La comparación de arquitecturas de la Fase 5 se entrena con `variable_shape`. La única excepción es la red de control, que se entrena también solo con `fixed_shape` para medir cuánto aportan los demás datos.
- **D-039.** Solo se entrena con ejemplos físicamente correctos: sin degenerados, sin bobinas dentro del plasma y sin plasmas con punta.
- **Pendiente:** si se quitan también los ejemplos con alguna bobina que no rodea el plasma (§4.4).

## 2. De dónde salen los datos

1. **ConStellaration** (Proxima, 2025): unas 158,000 formas de plasma cuasi-isodinámicas, sin bobinas.
2. **CoilStellaration** toma 14,496 de esas formas y, para cada una, sortea varios juegos de requisitos. Para cada juego, REGCOIL da un punto de partida y DESC optimiza las bobinas. Resultado: 266,549 ejemplos.
3. **Requisitos del benchmark = lo que consiguieron las bobinas de DESC**, no lo que se pidió al sortear. Por eso todo ejemplo es alcanzable por construcción.
4. **Split oficial por plasma:** 95 % `train` y 5 % `eval`. El `eval` es la prueba del benchmark: **nunca se entrena con él**.
5. **Nuestro split:** del `train` oficial apartamos otro 5 % de plasmas para validar y decidir (`configs/splits/val_boundaries_v1.txt`). Por eso nuestro train tiene 147,742 ejemplos y no 155,850.

### Qué contiene un ejemplo

| Parte | Tamaño | Qué es |
|---|---|---|
| Forma del plasma | 81 números que varían (de 90) | Coeficientes de Fourier de R y Z en un periodo |
| N_FP | 1 número (2, 3, 4 o 5) | Cuántas veces se repite el plasma al dar la vuelta |
| N_C | 1 número (4 a 8) | Cuántas bobinas distintas hay por medio periodo |
| Requisitos | 4 números | Distancia mínima entre bobinas (d_CC) y al plasma (d_CP), curvatura máxima (κ), error de campo máximo (ε) |
| Bobinas de referencia | N_C × 46 números | Para cada bobina, 15 coeficientes de x, de y y de z, y su corriente |
| Estrato | `tight`, `medium` o `loose` | Tercil del error de campo medio de la referencia; `tight` es el más difícil |

## 3. `fixed_shape` está dentro de `variable_shape`

`fixed_shape` son los ejemplos con N_FP = 3 y N_C = 5. Los 53,206 oficiales están todos en `variable_shape`.

- Entrenar con `variable_shape` **incluye** los datos de `fixed_shape` y añade unos 100,000 más.
- Un modelo de `variable_shape` puede presentarse a las dos pruebas del benchmark.
- Un mismo plasma puede aparecer con varios N_C (por ejemplo 3,4, 3,5 y 3,6). Por eso la suma de plasmas por celda de la §7 supera los 13,036.

## 4. Los problemas físicos

### 4.1 Ejemplos degenerados
DESC no encontró bobinas razonables y aun así el ejemplo se guardó. Definición (`is_degenerate`, BITÁCORA, Entrada 10), basta con una de estas condiciones:

| Criterio | `variable_shape` train | `fixed_shape` train |
|---|---|---|
| Error de campo ≥ 50 % | 20,592 | 8,346 |
| d_CP < 0.05 (bobinas casi pegadas al plasma) | 16,411 | 6,751 |
| Curvatura ≥ 10 (bobinas con quiebros) | 7,454 | 3,267 |
| d_CC < 0.02 (bobinas casi pegadas entre sí) | 488 | 180 |
| **Al menos una (degenerados)** | **21,050** | **8,520** |

Un buen error de campo es menos del 1 %; en el 98 % de los degenerados es de al menos el 50 %.

### 4.2 Bobinas de referencia dentro del plasma
Las bobinas deben rodear el plasma. Se comprobó, para cada ejemplo, si alguno de los 401 puntos de alguna bobina cae dentro de la sección del plasma en su propio ángulo. Es lo mismo que mide nuestra d_CP con signo (D-027).

| | `variable_shape` train | `fixed_shape` train |
|---|---|---|
| Ejemplos con bobinas dentro | 19,553 | 7,977 |
| … degenerados | 19,320 | 7,878 |
| … sanos | 233 | 99 |

El benchmark no lo detecta, porque su d_CP no tiene signo. Por eso esas referencias puntúan.

### 4.3 Plasmas con punta
En algunas formas, la sección del plasma tiene una punta tan afilada que el borde se cruza y forma un lazo diminuto (menos del 1 % del tamaño de la sección en los casos ampliados). Se mira en 97 cortes de medio periodo (basta por la simetría de stellarator) de dos maneras: si dos tramos del borde se cruzan (256 puntos por corte) y si la tangente del borde da un número de vueltas distinto de uno (2,048 puntos, con la derivada exacta; una curva cerrada sin cruces da exactamente una vuelta). La primera versión usaba solo 24 cortes y 128 puntos y encontraba 39 plasmas en `variable_shape`; la revisión independiente detectó que se escapaban casos.

| | `variable_shape` train | `fixed_shape` train |
|---|---|---|
| Plasmas con punta | 70 de 13,036 | 38 de 5,808 |
| Ejemplos de esos plasmas | 490 | 173 |
| … sanos | 25 | 7 |

### 4.4 Bobinas que no rodean el plasma (cuarta comprobación, decisión pendiente)
Lo encontró la revisión independiente. Una bobina modular rodea el plasma una vez, como un anillo. En algunos ejemplos, alguna bobina forma un lazo **al lado** del plasma, sin rodearlo (una bobina «de silla»). Es un filamento válido y esos ejemplos cumplen sus cuatro
requisitos, así que no es física incorrecta. Pero no es el tipo de bobina que el resto del dataset enseña, y es otra forma de solución que una red tendría que aprender.

**Cómo se mide.** Se toma una curva que va por dentro del plasma: la parte m = 0 de su forma, o el centro de cada sección si la primera se sale. Se comprueba que está dentro en 96 ángulos. Después se sigue cada bobina y se cuenta cuántas veces gira alrededor de esa curva en su propio plano; una bobina modular gira exactamente una vez.

| | `variable_shape` train | `fixed_shape` train | `variable_shape` val | `fixed_shape` val |
|---|---|---|---|---|
| Ejemplos con alguna bobina que no rodea el plasma | 13,581 | 5,299 | 767 | 298 |
| … entre los correctos (tras D-039) | **1,257** (1.0 %) | **345** (0.8 %) | 90 | 26 |
| Correctos si también se quitan | 125,177 | 41,480 | 6,881 | 2,267 |
| Plasmas sin curva interior válida (sus ejemplos no se pudieron comprobar) | 8 (87 ejemplos) | 8 (37) | 0 | 0 |

- La mayoría de los ejemplos con estas bobinas ya eran degenerados (12,324 de 13,581).
- Entre los correctos, están sobre todo en `medium` (546) y `loose` (643); en `tight`, 68.
- La revisión vio, en la validación, que estas bobinas llevan corriente normal (mediana 1.12 veces la media de su ejemplo).

### 4.5 Lo que sí está bien
- **Los requisitos son correctos.** Recalculadas con nuestra física, las cuatro métricas de las bobinas de referencia coinciden con los requisitos (200 ejemplos de `fixed_shape`; error máximo de 4 × 10⁻⁵).
- **Los plasmas no tienen otros defectos medidos.**

## 5. Por estrato

| Estrato | `variable_shape` train | Degenerados | Bobinas dentro | Correctos | `fixed_shape` train | Correctos |
|---|---|---|---|---|---|---|
| `tight` | 49,169 | 0 | 0 | 49,169 | 16,683 | 16,683 |
| `medium` | 49,291 | 70 | 79 | 49,195 | 15,839 | 15,827 |
| `loose` | 49,282 | 20,980 | 19,474 | 28,070 | 17,929 | 9,315 |

**Los problemas están casi todos en `loose`.** Tras el filtro, `loose` pasa de un tercio de los datos a un 22 %.

## 6. Nuestra validación

| | `variable_shape` | `fixed_shape` |
|---|---|---|
| Ejemplos / plasmas | 8,108 / 689 | 2,755 / 306 |
| Degenerados | 1,121 | 456 |
| Bobinas dentro (sanos) | 1,042 (16) | 430 (6) |
| Ejemplos de plasmas con punta | 17 | 5 |
| **Correctos** | **6,971** / 628 | **2,293** / 257 |
| … con alguna bobina que no rodea el plasma | 90 | 26 |
| `tight` / `medium` / `loose` (todos los ejemplos) | 2,766 / 2,685 / 2,657 | 982 / 849 / 924 |

Las decisiones se toman con los ejemplos correctos de validación. También se informa de todos, porque así puntúa el benchmark.

## 7. Por tipo de máquina (`variable_shape`, nuestro train)

| N_FP, N_C | Ejemplos | Plasmas | Degenerados | Bobinas dentro (sanos) | Con punta | **Correctos** | Plasmas correctos | Correctos con una bobina que no rodea |
|---|---|---|---|---|---|---|---|---|
| 2, 4 | 5,434 | 1,364 | 831 | 704 (21) | 36 | 4,579 | 1,195 | 99 |
| 2, 5 | 5,403 | 1,372 | 729 | 647 (9) | 28 | 4,664 | 1,177 | 59 |
| 2, 6 | 5,373 | 1,368 | 773 | 724 (10) | 23 | 4,589 | 1,172 | 15 |
| 2, 7 | 5,539 | 1,372 | 808 | 787 (24) | 30 | 4,707 | 1,160 | 16 |
| 2, 8 | 5,643 | 1,367 | 816 | 796 (23) | 42 | 4,803 | 1,154 | 23 |
| 3, 4 | 10,067 | 2,652 | 1,608 | 1,444 (11) | 39 | 8,446 | 2,233 | 209 |
| **3, 5 (`fixed_shape`)** | **50,451** | **5,808** | **8,520** | **7,977 (99)** | **173** | **41,825** | **4,900** | **345** |
| 3, 6 | 10,586 | 2,681 | 1,765 | 1,693 (15) | 45 | 8,806 | 2,199 | 66 |
| 4, 4 | 11,149 | 2,682 | 1,266 | 1,156 (6) | 26 | 9,872 | 2,455 | 210 |
| 4, 5 | 11,373 | 2,706 | 1,222 | 1,131 (5) | 33 | 10,141 | 2,450 | 65 |
| 4, 6 | 2,396 | 603 | 269 | 247 (1) | 3 | 2,126 | 539 | 16 |
| 4, 7 | 2,494 | 611 | 262 | 249 (6) | 5 | 2,226 | 547 | 13 |
| 4, 8 | 2,413 | 608 | 283 | 269 (0) | 7 | 2,130 | 546 | 17 |
| 5, 4 | 11,729 | 2,936 | 1,078 | 970 (2) | 0 | 10,649 | 2,753 | 81 |
| 5, 5 | 2,585 | 671 | 274 | 247 (0) | 0 | 2,311 | 611 | 12 |
| 5, 6 | 2,603 | 667 | 266 | 249 (1) | 0 | 2,336 | 612 | 7 |
| 5, 7 | 2,504 | 662 | 280 | 263 (0) | 0 | 2,224 | 600 | 4 |
| **Total** | **147,742** | **13,036** | **21,050** | **19,553 (233)** | **490** | **126,434** | **11,704** | **1,257** |

- **El reparto es muy desigual.** La celda de `fixed_shape` tiene un tercio de los datos; varias celdas tienen unos 2,200 ejemplos útiles.
- **No existen** las combinaciones 3,7, 3,8 ni 5,8 en el benchmark, como dice el paper.
- **Coste:** el cálculo físico de cada paso crece con N_FP · N_C² (la distancia al plasma, con N_FP · N_C). De media, con los datos correctos, cuesta **1.19 veces** lo de `fixed_shape`, siempre que cada batch tenga un solo tipo de máquina.

## 8. El sentido de θ

| N_FP | Plasmas recorridos «al revés» |
|---|---|
| 2 | 23 de 1,419 (1.6 %) |
| 3 | 2,094 de 5,900 (35.5 %) |
| 4 | 29 de 2,763 (1.0 %) |
| 5 | 23 de 2,954 (0.8 %) |

- Se unificará el sentido al empezar la Fase 5 (aprobado por Miguel el 2026-12-20). Se detecta con el signo del área de la sección.
- En `fixed_shape` basta el signo de `z_sin[1,0]`. En `variable_shape` discrepa en 118 plasmas: hay que usar el área.
- La transformación deja la superficie igual (10⁻¹⁵ m) y también las métricas. La d_CP medida en la malla oficial cambia hasta un 0.06 % porque los puntos caen en otro sitio; con una malla 7 veces más fina, 0.002 %.

## 9. Requisitos de los ejemplos correctos (`variable_shape`, nuestro train)

| Requisito | p5 | p25 | Mediana | p75 | p95 |
|---|---|---|---|---|---|
| d_CC / a | 0.295 | 0.426 | 0.539 | 0.649 | 1.106 |
| d_CP / a | 0.536 | 0.729 | 0.867 | 1.021 | 1.347 |
| a · κ máx. | 1.74 | 2.42 | 3.31 | 4.29 | 5.26 |
| ε máx. | 0.86 % | 1.73 % | 3.31 % | 9.19 % | 27.1 % |

ε es el error de campo **máximo** sobre la superficie; los estratos se definen con el medio, por eso las cifras no coinciden con los umbrales de 0.31 % y 1.25 %.

## 10. Qué usamos y qué no

| Conjunto | Uso |
|---|---|
| `variable_shape`, nuestro train, correctos: 126,434 | **Entrenamiento** de todas las redes de la Fase 5 (125,177 si se quitan las bobinas que no rodean el plasma) |
| Celda 3,5 de nuestro train, correctos: 41,825 | Solo para el control entrenado únicamente con `fixed_shape` |
| `variable_shape`, nuestra validación, correctos: 6,971 | Decidir. También se informa sobre los 8,108 |
| Split `eval` oficial (8,058 en `variable_shape`, 2,771 en `fixed_shape`) | Solo la confirmación final, sin filtrar: es el benchmark |
| Ejemplos degenerados, con bobinas dentro o con punta | **No se usan para entrenar** (D-039) |
| Las 75,514 formas de ConStellaration con N_FP = 3 sin bobinas | No, por ahora (D-037) |
| Las 13,433 bobinas de DESC sin métricas | No: no tienen requisitos |
| Bobinas de REGCOIL | No |
| Plasmas inventados o mezclados | No (D-037) |

## 11. Cómo reproducir

```bash
JAX_PLATFORMS=cpu uv run python scripts/fase3/count_training_data.py fixed_shape variable_shape   # ~1 h la 1.ª vez
uv run python scripts/fase3/official_data_audit.py --n 200    # requisitos recalculados en fixed_shape
```

La comprobación de bobinas dentro del plasma se guarda por bloques en `outputs/fase3/count/`. Al repetir, solo se recalcula el resto.

## 12. Límites de estas cifras

- Las bobinas se comprueban en 401 puntos y el plasma en 128 por corte. Un cruce más pequeño que esa separación podría escaparse.
- Las puntas se buscan en 97 cortes de medio periodo; una muy localizada entre dos cortes podría no verse.
- La cuarta comprobación no se pudo hacer en 8 plasmas sin una curva interior válida.
- Los requisitos recalculados son una muestra de 200 ejemplos de `fixed_shape`, no todos.
- Los estratos son los del benchmark: dependen del error de campo **medio** de la referencia.
