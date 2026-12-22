# ¿Aumentar o no aumentar? Ruptura distribucional de simetría (Lawrence et al., 2026)

- **Referencia:** H. Lawrence, E. Hofgard, V. Portilheiro, Y. Chen, T. Smidt y R. Walters, *To Augment or Not to Augment? Diagnosing Distributional Symmetry Breaking*, ICLR 2026. arXiv:2510.01349. Clave `lawrence2026augment`.
- **Nivel de lectura:** §1–2, §5 (Tablas 1–3) y apéndice D parcial; teoría de regresión ridge solo el enunciado.
- **Apuestas:** cuestiona el aumento por simetría exacta como remedio de la generalización (A4 en su variante simétrica); apoya medir antes de aumentar.

## Qué problema resuelve
La teoría del aumento y de las redes equivariantes supone que `x` y `g·x` son igual de probables. Si el conjunto de datos está **canonicalizado** (orientaciones preferidas), esa suposición falla y el aumento puede dañar.

## Cómo lo hace
- **Métrica `m(p_X)`:** test de dos muestras con un clasificador que distingue datos originales de datos transformados aleatoriamente (§2). 0.5 = simétrico; 1 = totalmente canonicalizado.
- **Métrica `t(p_X,Y)`:** cuánto empeora la predicción de la etiqueta al rotar (símbolo ligado a la tarea; §5.1).
- Teoría con ridge sin sesgo y rasgos infinitos: si hay correlación entre rasgos invariantes y no invariantes, el aumento puede aumentar el riesgo en exceso (Fig. 3).

## Resultados (con sección o tabla)
- `m(p_X)` altísima en todos los datasets (Tabla 3 del apéndice): QM9 97.6 %, QM7b 89.9 %, MNIST con C4 87.5 % (el óptimo teórico), ModelNet40 92.5 %.
- Tabla 1 (3 seeds): en **ModelNet40 sin aumento** (FF) se obtiene 78.1 % frente a 62.4 % con aumento en train+test y 60.1 % con red equivariante: **aumentar daña**. En QM7b y QM9 ocurre lo contrario: aumento y equivarianza mejoran (QM9 |µ| 275 → 243 con aumento, 131 con red equivariante).
- La diferencia se explica en parte por si el sesgo de orientación predice la etiqueta (`t` mayor en ModelNet, ≈1.02–1.05 en QM9; Tabla 2).

## Ventajas
- Da un diagnóstico baratísimo previo al experimento (un clasificador entrenado en minutos).
- Pone nombre a algo que el dataset de CoilStellaration tiene: **convención fija de fase y quiralidad**.

## Desventajas y límites
- Grupos de rotaciones 3D y moléculas o nubes de puntos; nuestros grupos son Z₂ discretos.
- No hay regla de umbral: los propios autores dicen que no saben cuándo `m` es demasiado alto (§5.1).

## Relación con nuestro proyecto
(Medida propia, NumPy, `data/literature/L7_geometria/sym_checks/`.)
- Test de dos muestras (MLP pequeño en NumPy, 50 % de fronteras para entrenar y 50 % para probar, pares original-transformada por frontera) sobre las 14,496 fronteras, por N_FP, tras canonicalizar θ:
  **medio periodo: exactitud 0.984–0.996; reflexión (quiralidad): 0.991–0.992** en N_FP = 2–5. Casi totalmente canonicalizado, al nivel de QM9 y por encima de ModelNet40.
- Causa concreta: signos fijos de los modos impares: |media|/σ de `r_cos[1, −1]` es 1.71 y de `z_sin[1, −1]` 1.36 (N_FP = 3). El medio periodo multiplica por (−1)ⁿ y los cambia.
- Distancia al vecino más cercano en coeficientes estandarizados (mitad de fronteras como referencia): mediana de 4.3–5.4 para fronteras propias retenidas; **7.6–9.1** con medio periodo; **13–61** con la reflexión.
- Validé las transformaciones exactas con un Biot–Savart propio en NumPy (3 instancias de entrenamiento; mi ε medio difiere de DESC en ≤ 2 %): ε máx. idéntico a 10 cifras para θ→−θ, medio periodo (bobinas
  rotadas −π/N_FP, reflejadas y con parámetro invertido, reordenadas por φ) y z→−z (parámetro invertido, corrientes sin cambio). Las copias respetan además orden, orientación y φ ∈ [0, π/N_FP]. Pero **el signo de z de los centroides se invierte en todas las ranuras** (de +0.03…+0.14 a −0.03…−0.14): fuera de la convención del dataset.
- Conclusión: copias exactas con etiqueta exacta y objetivos exactamente factibles, **pero de otra distribución**. El caso ModelNet40 (aumentar daña) es el análogo cercano; QM9 muestra que no es seguro.
- Puro, solo cambia el entrenamiento.

## Idea accionable
El aumento exacto (medio periodo y reflexión) como **tarea auxiliar con 10–25 % del batch**, control = receta actual, pasos y parámetros iguales; criterio en `_sintesis.md` E-S3. Se descarta si strict en sanos baja o no sube ≥ 3 puntos.
