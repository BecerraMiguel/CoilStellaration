# Fase 4 — Criterios fijados antes de medir

Escrito el 2026-12-23, **antes** de ejecutar el estudio. Código: `src/coilgen/analysis/convergence.py` y `scripts/fase4/`. Resultados e
interpretación: `04_fase4_informe.md`.

**Lo que ya sabíamos,** y por tanto no es una predicción a ciegas. Al preparar el plan se miraron 25 referencias de *train* con la malla de
entrenamiento. En 3 de 24 casos, d_CC seguía saliendo un 6, un 8 y un 60 % mayor que la real tras 20 desplazamientos. En un paso suelto, el error de
campo se quedaba corto entre un 4 y un 10 % de media. En un caso, 64 puntos por bobina exageraban el campo un 38 %. El estudio usa filas de
validación, así que esos casos no se repiten.

**Muestra.** 12 referencias de cada una de las 17 combinaciones (N_FP, N_C), de nuestra validación y solo filas que pasan las cuatro comprobaciones
(D-039, D-040), más 100 predicciones de la receta D-026/D-027 (seed 1, `fixed_shape`, objetivos sanos). Elegidas al azar con semilla fija, sin mirar
resultados. `test` no se usa. Nada de esto entrena ni elige un modelo.

**Definiciones.**

- **Valor real:** malla muy fina más un afinado local alrededor del peor punto.
- **Error de una malla:** diferencia con el valor real, en % del valor real de ese diseño. Positivo si la malla ve el diseño *mejor* de lo que es
  (distancias mayores, curvatura o campo menores), que es el error peligroso.
- **Error que queda:** el del peor valor visto entre 20 desplazamientos al azar. Es lo que la red no vería nunca, aunque entrene muchos pasos.
- **Error de un paso:** el de un desplazamiento suelto.

| # | Medida | Criterio | Si no se cumple |
|---|---|---|---|
| **C0** | Valor real: cambio al duplicar los puntos de partida | < 0.05 % en el percentil 95 | Afinar más antes de seguir |
| **C1** | Error que queda con la malla de entrenamiento, percentil 95 del valor absoluto | d_CC ≤ 2 %; d_CP ≤ 1 %; curvatura ≤ 1 %; campo ≤ 5 % | Refinar solo esa malla |
| **C2** | Error de un paso, mediana | Menor que el margen de esa métrica: 4, 3, 3 y 15 % | Refinar solo esa malla |
| **C3** | Malla con la que se elige el checkpoint: decisión strict frente a la oficial, 3 seeds en `val-full` | Coincide en ≥ 99 % de los casos | Subir a la malla más barata que cumpla |
| **C4** | Coste de un paso con las mallas nuevas, T4, batch 96 | ≤ 25 % más que con las actuales | Consultar a Miguel antes de fijarlas |
| **C5** | Protección contra colapsos en las referencias válidas de *train* y validación | Vale cero en todas | Bajar los umbrales |
| **C6** | Entrenamiento corto, pérdida nueva menos vieja, 3 seeds, 560 casos emparejados | Límite inferior del IC 95 % de ΔS > −0.03 y ningún paso con NaN | Apagar los cambios de uno en uno y consultar a Miguel |
| **C7** | Evaluador: `val-full` de fixed en una T4 (sustituye a «100 veces más rápido que DESC») | < 10 min, con las métricas iguales a las guardadas | Se informa como no cumplido |

**Regla de los márgenes de geometría:** percentil 95 del error que queda, redondeado hacia arriba a 0.5 puntos, más un 2 % por la imprecisión de la red
(`01_eda.md`, A7). Nunca por debajo de 4 % (d_CC), 3 % (d_CP) y 3 % (curvatura). Si pide más de un punto por encima de esos valores, se refina la
malla en vez de subir el margen. El margen del campo sigue en el 15 %.

**Límites conocidos.** Las predicciones son solo de `fixed_shape`, porque no hay una red entrenada para las otras 16 combinaciones. C6 detecta daños
grandes, no mejoras pequeñas: son 4,000 pasos con física, el 4 % de un entrenamiento completo.
