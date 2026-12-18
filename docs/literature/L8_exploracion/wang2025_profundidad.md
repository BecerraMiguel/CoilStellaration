# Profundidad frente a anchura en MLP residuales (Wang et al., 2025)

- **Referencia:** K. Wang, I. Javali, M. Bortkiewicz, T. Trzciński y B. Eysenbach, *1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities*, NeurIPS 2025. arXiv:2503.14858. Clave `wang2025layer`.
- **Nivel de lectura:** §1, §4 y apéndices A y B.3. Contexto: `jolicoeur2025less` (§2, §4 y Tabla 1), `royeazar2025tiny` (resumen), `lim2026recursive` (texto completo, 4 páginas).
- **Apuestas:** fuera de A1–A8. Alternativa a ensanchar la red.

## Qué problema resuelve
Los MLP de refuerzo tienen 2–5 capas y crecen en anchura. Prueban a hacerlos profundos con bloques residuales, LayerNorm y Swish: **los mismos ingredientes que nuestra red**.

## Cómo lo hace
Profundidad de 4 a 64 capas densas (hasta 1,024 en un entorno), con anchura 256 y aprendizaje contrastivo condicionado por objetivos, con datos nuevos continuamente.

## Resultados (con sección o tabla)
- **Tabla 1**, de 4 a 64 capas: mejora en los 10 entornos, entre 1.8 y 1,051 veces (el extremo parte de 0.06).
- **Anchura frente a profundidad** (§4.4, Fig. 4): pasar de 4 a 8 capas con anchura 256 supera a la red más ancha en los tres entornos probados.
- La mejora llega a **saltos** en profundidades críticas, no de forma gradual (§4.3).
- El batch grande solo ayuda con redes profundas (§4.4, Fig. 7).
- Generaliza mejor a pares inicio–objetivo no vistos al crecer la profundidad (Fig. 11).
- **Negativos:** con datos fijos (offline) **no** hay mejora y 4 capas suele ser lo mejor (§4.4); tres algoritmos clásicos no mejoran más allá de 4 capas (apéndice A.2).

## Ventajas
- Misma familia de red; un cambio de dos números en la configuración.

## Desventajas y límites
- Aprendizaje por refuerzo: métrica, pérdida y datos distintos. Nuestra red ya tiene 14 capas densas, por encima de la profundidad base de 4; parte de la ganancia puede estar ya cobrada.
- La mejora depende de recibir datos nuevos. Es una advertencia directa para nuestra mitad etiquetada.

## Relación con nuestro proyecto
- El MLP de 6 bloques se heredó de la receta pública; **no hemos probado otra profundidad**.
- A iguales parámetros: 24 bloques de anchura 384 dan ~7.2 M, frente a los 7.3 M de 6 × 768. Cómputo y tamaño del ONNX casi iguales; el grafo es más largo.
- **Alternativa con pesos compartidos** (bucle de profundidad fija, sin física: puro). La evidencia es contradictoria. A favor, en Sudoku con 1,000 ejemplos: 87.4 % con 2 capas y más vueltas frente a 79.5 % con 4
  (`jolicoeur2025less`, Tabla 1). En contra: un análisis independiente atribuye la ganancia a la supervisión intermedia y no a la recursión (35.7 → 39.0 %, citado en su §2); el grueso del acierto llega en la primera vuelta
  (`royeazar2025tiny`); y en un sustituto de elementos finitos la variante TRM no entra en el frente de Pareto (`lim2026recursive`, §III-C).
- Sin el residuo real, iterar no es refinar: cada vuelta solo ve la entrada y su propio estado.

## Idea accionable
6 × 768 (control) frente a 12 × 544 y 24 × 384, con la misma receta y los mismos pasos.
- **Condición:** hacerlo **con** fronteras frescas reales (E2 de L3) o, como mínimo, con mezclas corregidas. Con los datos fijos, el artículo predice un resultado nulo.
- **Coste:** 2 cribas de 1 seed (2 × ~80 min); 2 seeds más de la mejor.
- **La descartaría:** ninguna variante baja la mediana de ε/objetivo en validación un 10 % ni sube strict en sanos 3 puntos con 3 seeds.
