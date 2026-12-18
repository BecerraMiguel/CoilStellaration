# Aprendizaje primal-dual auto-supervisado, PDL (Park y Van Hentenryck, 2022)

- **Referencia:** S. Park y P. Van Hentenryck, *Self-Supervised Primal-Dual Learning for Constrained Optimization*, AAAI 2023. arXiv:2208.09046. Clave `park2022selfsupervised`.
- **Nivel de lectura:** texto completo del artículo; apéndice C parcial; el D (más configuraciones) no.
- **Apuestas:** matiza A2: qué se gana con multiplicadores por instancia. Relacionada con DC3.

## Qué problema resuelve
Con una penalización de peso fijo, la red elige mal entre objetivo y restricciones: un peso bajo deja violaciones y uno alto estropea el objetivo. Además, un único peso por
restricción no se adapta a cada instancia.

## Cómo lo hace
- Imita el método del Lagrangiano aumentado (ALM). Una red primal predice la solución; otra, dual, predice los multiplicadores **de cada instancia**.
- Pérdida primal: objetivo + multiplicadores × restricciones + (ρ/2) × violación al cuadrado (ec. 5).
- Alterna: entrena la primal con la dual congelada, entrena la dual hacia `max(μ + ρ g, 0)` (ec. 7) y sube ρ si la violación máxima no baja lo suficiente (ec. 8 y 9).
- En inferencia basta la red primal: un solo pase.

## Resultados (con sección o tabla)
| Problema | Método | Hueco (%) | Violación máx. |
|---|---|---|---|
| QP convexo (Tabla 1) | PDL | 0.176 | 0.005 (igualdad), 0.001 (desigualdad) |
| | Penalización auto-supervisada | 0.680 | 0.048 / 0.030 |
| | DC3 | 6.219 | 0 / 0 |
| | MAE + penalización (supervisado) | 0.093 | 0.031 / 0.016 |
| AC-OPF, caso 57 (Tabla 3) | PDL | 0.21 | 0.01 |
| | Penalización auto-supervisada | 9.73 | 0.03 |
| | **MSE + penalización (supervisado)** | **0.05** | 0.02 |
| AC-OPF, caso 118 (Tabla 3) | PDL | 0.73 | 0.04 |
| | **MSE + penalización (supervisado)** | **0.37** | 0.05 |

- En QCQP (Tabla 2), hueco medio 0.14 % frente a 0.12 % de ALM y 0.66–1.07 % de los supervisados. **Es el mejor de 10 modelos por instancia**, no un solo pase.
- El coste de entrenar es similar al supervisado; el ahorro está en no generar etiquetas (Tabla 4).

## Ventajas
- Pesos por instancia sin ajustarlos a mano, y sin cambiar la inferencia.
- Muestra que una penalización simple puede quedarse muy lejos en problemas no convexos (9.73 % frente a 0.21 %).

## Desventajas y límites
- La penalización con la que compara es de valor absoluto, no al cuadrado (§5): no es nuestra receta.
- **No siempre gana la pérdida por objetivo**: en AC-OPF, la regresión con penalización obtiene menor hueco, con violaciones parecidas.
- Dos redes, bucle externo y varios hiperparámetros. Problemas de hasta 412 variables.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **El motivo clásico para usar ALM casi no existe aquí.** Con penalización cuadrática, la solución queda algo fuera porque el objetivo tira de ella. Nuestro problema es de
  factibilidad: no hay objetivo que tire, salvo el ancla de peso 0.02. Si una instancia es factible, el mínimo de los hinges al cuadrado es cero, y los márgenes ya empujan hacia dentro.
- Lo que sí aportaría un multiplicador por instancia es **reponderar las difíciles**. La receta ya reparte el esfuerzo con `log1p`: el gradiente de `log(1 + L)` va como √L/(1 + L), máximo en L = 1
  y algo más de la mitad en L = 10. No las ignora, pero tampoco las prioriza.
- Solo el 4 % de los incumplimientos de ε está a menos del 5 %. Un método para afinar el último tramo no ataca el fallo típico.
- Si el problema es de generalización, reponderar instancias de entrenamiento ya resueltas no ayuda.

## Idea accionable
Prioridad baja. Versión mínima, sin red dual: un peso por fila etiquetada, `w ← min(w·(1 + η·violación), w_max)`, normalizado por batch.
- **Control:** misma receta, red y pasos. **Coste:** 1 seed a 100,000 pasos y, si promete, 2 más (3 × 75 min).
- **La descartaría:** que E1 muestre que las filas de entrenamiento ya se cumplen; en ese caso ni se lanza.
