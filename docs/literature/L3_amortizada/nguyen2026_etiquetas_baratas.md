# Arrancar con etiquetas baratas y seguir con el objetivo (Nguyen et al., 2026)

- **Referencia:** K. Nguyen, P. Ellinas, A. Bhagavathula y P. L. Donti, *Cheap Thrills: Effective Amortized Optimization Using Inexpensive Labels*, 2026 (preprint). arXiv:2603.05495 (v2). Clave `nguyen2026cheap`.
- **Nivel de lectura:** texto completo del artículo y apéndices A y B.
- **Apuestas:** apoya A2 y el orden «MSE y luego física»; cuestiona mantener el ancla de regresión durante la fase física.

## Qué problema resuelve
La regresión necesita etiquetas caras y buenas. La pérdida por objetivo no las necesita, pero su paisaje es difícil y depende mucho de la inicialización.

## Cómo lo hace
1. Genera etiquetas baratas e imprecisas (solver con poco tiempo o un modelo simplificado).
2. Preentrena por regresión y **para en el mínimo de una pérdida de mérito** (objetivo + penalización fuerte), no en el mínimo del MSE.
3. Sigue con la pérdida por objetivo, sola.

## Resultados (con sección o tabla)
- **Problema sintético no convexo** (Tabla 1, 4 seeds; el objetivo se minimiza): la penalización pasa de −0.06 a −3.29 con violaciones similares. El solver da −2.40, con violación nula; el −3.29 se logra
  con una violación media de igualdad de 0.96, así que no es «mejor que el solver». En el método factible (FSNet), de −0.73 a −3.28.
- **Regresión sola**, con etiquetas buenas: violación media de igualdad 10.7. No sirve.
- **Separar fases gana a mezclar pérdidas** (Tabla A.1): por fases −3.28; sumar regresión y objetivo en cada paso +2.68; mitad de instancias con cada pérdida −0.33; sin etiquetas −0.73.
- **Pasarse de regresión perjudica** (Tabla A.3): arrancar en la época 250, la de menor mérito, da −2.60; en la 500 da −0.05, peor que no preentrenar (−0.73).
- La calidad de las etiquetas casi no importa y bastan unas 800 (Fig. 5). Etiquetas al azar empeoran (Tabla 3).
- La pérdida de entrenamiento más baja no predice mejor resultado final; la de mérito, sí (Fig. 7).

## Ventajas
- Evidencia directa, y reciente, sobre cómo combinar regresión y objetivo.
- Cambios mínimos en una receta existente.

## Desventajas y límites
- Preprint; sin garantías teóricas (§4.5). La ablation de mezcla es en un solo problema sintético y con 800 etiquetas malas.
- Los autores avisan de que la curva en U del mérito no siempre aparece.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Nuestra receta ya es ese esquema: 3,000 pasos de MSE y 100,000 de pérdida física. El hallazgo «menos MSE no da más nota» coincide con su Fig. 7.
- **Diferencia 1:** mantenemos un ancla a la referencia (peso 0.02) en la mitad etiquetada del batch. Es la variante «mezclada». Su efecto aquí debería ser pequeño: con un
  error cuadrático normalizado menor que 1 aporta menos de 0.02, y con el exceso mediano de ε un solo punto de la rejilla ya aporta ~1 al término de campo. Solo pesa cerca de la factibilidad.
- **Diferencia 2:** paramos el MSE a los 3,000 pasos fijos, no por S en validación.
- Ninguna de las dos explica que ε falle por un 85–91 %.
- Puro y sin cambios en ONNX.

## Idea accionable
Prueba barata, para acompañar a otra y no como línea principal: ancla a 0 desde el paso 20,000.
- **Control:** receta actual, mismas seeds. **Coste:** 3 × 75 min.
- **Métrica:** strict en sanos y fracción de instancias con ε a menos del 5 % del objetivo.
- **La descartaría:** una diferencia menor de 3 puntos, que es lo que esperamos.
