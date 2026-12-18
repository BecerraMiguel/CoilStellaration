# Fase 3 — Diagnósticos E1–E6: criterios fijados antes de ejecutar

Escrito el 2026-12-18, **antes** de calcular ningún resultado de E1–E6. Código: `src/coilgen/analysis/diagnostics.py` y
`scripts/fase3/diagnostics.py`. Resultados e interpretación: `03_fase3_informe.md`.

**Reglas comunes.** Track `fixed_shape`. Solo objetivos sanos (`is_degenerate`) de nuestro split de validación; `test` no se usa. Modelo de
referencia: receta con D-026/D-027, **seed 1** (la que se confirmó con DESC). Muestras elegidas por hash, sin mirar resultados. Intervalos del 95 % por
bootstrap de fronteras. Nada de esto entrena ni elige un modelo para publicar.

**Lo que ya sabíamos** y por tanto no es una predicción a ciegas: en `test`, el 63 % de las instancias sanas no lo resuelve ninguna de 3 seeds (E4 parte de
ahí) y los optimizadores dentro del grafo llegan a ~100 % strict (E5 no puede sorprender en el corrector conjunto).

| # | Medida | Lectura fijada de antemano |
|---|---|---|
| **E1a** | Energía del mapa B·n/\|B\| de las predicciones por modo (m, n por periodo), en aciertos y fallos. ε_max que quedaría si un corrector perfecto anulase todos los modos con \|m\| ≤ M, \|n\| ≤ N | Si los modos de la frontera (\|m\|, \|n\| ≤ 4) contienen **más del 50 %** de la energía en los fallos, el error es de baja frecuencia y no hace falta un operador de alta resolución. El k_max útil es el menor que deja el 90 % dentro |
| **E1b** | Fracción de la energía del operador (potencial de corriente a distancia d → B·n) en la diagonal de Fourier, sobre muchas fronteras | «Casi diagonal» se mantiene si la mediana es **≥ 80 %** a la distancia objetivo d_CP. Es la premisa de usar capas espectrales para la física |
| **E2** | SVD del jacobiano de B·n/\|B\| respecto a los 225 coeficientes. Para mejorar cada métrica geométrica un 5 % por su gradiente: cambio de ε_max, con y sin proyección al espacio nulo del campo, y parte del gradiente que sobrevive | Campo y geometría son **separables** si, proyectando, sobrevive ≥ 50 % de la norma del gradiente en las tres métricas y ε_max cambia < 5 % |
| **E3** | Coseno entre los gradientes de las cuatro pérdidas respecto a los pesos, por batch, y cuánto cambiaría el paso con PCGrad | Hay **conflicto relevante** si la mediana del coseno campo–geometría es < −0.1 **y** PCGrad cambia el paso > 10 % |
| **E4** | Strict y S de: seed media, promedio de coeficientes de 3 y 6 seeds, y mejor de 6 (oráculo). Distancia entre seeds en mm | El mejor de 6 supera a la seed media en **≥ 10 puntos** → hay margen en generar y elegir (puerta G4). El promedio la supera en **≥ 3 puntos** con IC sin el cero → parte del error es varianza, y conviene promediar o destilar |
| **E5** | Desde predicciones fallidas, corrección offline con tres correctores ideales: conjunto (LM sobre todo), alternado con geometría libre y alternado con geometría en el espacio nulo del campo. Strict en la rejilla oficial y distancia en mm recorrida | El reparto con prioridad **funciona** si el espacio nulo resuelve ≥ 10 puntos más que el libre **y** ≥ 80 % de lo que resuelve el conjunto |
| **E6** | Strict y S en filas de **entrenamiento** sanas frente a validación (mismo modelo, misma mezcla de estratos) | Diferencia **< 5 puntos** → el límite es de ajuste (capacidad, optimizador, duración). **> 15 puntos** → el límite es de generalización (datos, aumento, regularización). Entre medias, ambos |

E6 se añadió al plan aprobado antes de ejecutar nada: es barato y decide entre dos familias enteras de remedios.

**Límites conocidos.** E4 mide seeds de una misma receta: un resultado negativo no descarta modelos diseñados para ser diversos. E5 usa optimizadores exactos: prueba
el reparto del trabajo, no que una red lo aprenda. E1b describe la física, no el mapa frontera → bobinas que aprende un modelo puro. E3 mide el final del
entrenamiento; el conflicto pudo ser otro al principio.
