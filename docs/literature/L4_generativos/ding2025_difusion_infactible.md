# Por qué un generativo supervisado da soluciones infactibles (Ding et al., 2025)

- **Referencia:** S. Ding, Y. Zhou, K. Hu, X. Yao, J. Yan, X. Tang y Y. Shi, *Diffusion-based learning framework for Constrained Nonconvex Optimization with Weighted
  Bootstrapped Refinement* (DiOpt), aceptado en ICML 2026 según arXiv. arXiv:2502.10330. Clave `ding2025diffusion`.
- **Nivel de lectura:** §1, §4–7, apéndices B y H.4; demostración del Teorema 1 (apéndice A) sin revisar.
- **Apuestas:** cuestiona con fuerza la variante generativa de A5 entrenada con las bobinas DESC; apoya A2.

## Qué problema resuelve
Usar difusión para dar soluciones de optimización con restricciones. Los autores preguntan por qué los generativos entrenados con soluciones óptimas casi nunca cumplen las restricciones.

## Cómo lo hace
- **Argumento:** el óptimo suele estar justo en el borde de varias restricciones. Un generativo aprende una nube pequeña alrededor del óptimo, y casi toda la nube cae fuera.
- **Teorema 1 (programación lineal):** con el óptimo en el cruce de d restricciones, la parte de una bola pequeña a su alrededor que es factible es del orden de 1/2^d.
- **DiOpt:** primer tramo supervisado; después la red genera varias soluciones, las pesa por factibilidad y calidad, y aprende de las mejores (algoritmo 1). En inferencia genera 64 y elige con las
  restricciones del problema (ec. 16).

## Resultados (con sección o tabla)
Porcentaje de soluciones factibles, Tabla 2:

| Problema | Flujo rectificado supervisado, mejor de 64 | DC3 | DiOpt |
|---|---|---|---|
| QPSR | 0.00 | 20.65 | 81.87 |
| CQP | 0.00 | 0.00 | 69.95 |
| Retargeting | 100 | 95.86 | 100 |
| ACOPF57 | 81.33 | 94.00 | 93.33 |
| ACOPF118 | 0.00 | 43.00 | 84.33 |

- El flujo rectificado se queda cerca en el objetivo (0.43 % de diferencia en QPSR) y aun así no es factible nunca. **Estar cerca no basta.**
- El apéndice B argumenta que sacar más muestras no rescata al modelo supervisado cuando su distribución está mal colocada.
- Las restricciones activas medias van de 0.97 (Retargeting) a 51.55 (CQP) (Tabla 10); los ceros aparecen donde hay muchas, aunque ACOPF57, con 6, va bien.

## Ventajas
- Señala la causa, no solo el síntoma, y la contrasta en cinco problemas.
- El remedio usa las restricciones al entrenar, como nuestra receta.

## Desventajas y límites
- El teorema supone restricciones en direcciones aleatorias e independientes y un cruce de tantas restricciones como dimensiones.
- El entrenamiento es costoso (§7) y la selección final evalúa el problema: en nuestro caso sería híbrida.
- El baseline de flujo es una implementación de los autores de DiOpt.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Tenemos justo la situación del Teorema 1.** Nuestros requisitos son las métricas que alcanzó la referencia, así que la bobina de referencia está en el borde de las cuatro restricciones a la
  vez. Con ruido pequeño e independiente, la parte válida sería del orden de 1/2⁴ ≈ 6 %, y solo si el ruido está muy por debajo de los márgenes. Además ε y κ son máximos: varios puntos pueden
  estar cerca del límite y bajarla más.
- Explica por qué la regresión MSE da ≤ 0.12 % de strict en sanos y anuncia lo mismo para un flow matching entrenado con DESC. **Quitar el promedio de modos no quita este problema.**
- Remedio puro disponible: entrenar con los requisitos relajados (la misma bobina con objetivos peores), que coloca el dato dentro del conjunto válido. Es A4, no A5.
- Nuestra pérdida con márgenes ya apunta hacia dentro.

## Idea accionable
No entrenar un flow matching con bobinas y requisitos originales. Si se llega a probar, solo con pérdida física sobre la muestra final o con requisitos relajados.
- **Control barato, sin entrenar:** añadir ruido de 0.1, 0.5 y 1.5 mm RMS a referencias sanas y medir strict. La Fase 1 ya dio el rango de 0.05–0.5 mm.
