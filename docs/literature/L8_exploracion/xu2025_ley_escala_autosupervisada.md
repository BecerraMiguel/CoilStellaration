# Cuánto baja el hueco con más instancias en optimización amortizada sin etiquetas (Xu et al., 2025)

- **Referencia:** W. Xu, J. Han y R. Lai, *Self-Supervised Amortized Neural Operators for Optimal Control: Scaling Laws and Applications*, 2025 (preprint). arXiv:2512.24897. Clave `xu2025amortized`.
- **Nivel de lectura:** introducción, §2, enunciado del Teorema 2 (§3), §6.5 y conclusiones. La demostración (§4) no se ha revisado.
- **Apuestas:** apoya A2 y la parte «datos por física» de A4. Cuestiona que baste con añadir fronteras al azar.

## Qué problema resuelve
Aprender en un solo pase el mapa «instancia de un problema de control óptimo → control», minimizando el propio coste a través del simulador. Es la misma estructura que nuestra
pérdida física: sin etiquetas y con muchas instancias. Pregunta cuánto mejora al añadir instancias.

## Cómo lo hace
- Red entrenada con Adam contra el coste, derivando a través del simulador (Algoritmo 1).
- Teorema 2: cota del exceso de riesgo que decae como n^(−2(s+α)/(D+2(s+α))), salvo términos logarítmicos. D es la dimensión **intrínseca** de las instancias y s+α la regularidad de la solución. La
  dimensión ambiente no entra en el exponente.
- Lo comprueba con un regulador lineal-cuadrático, obstáculos gaussianos y laberintos.

## Resultados (con sección o tabla)
- **Regulador** (Fig. 11): exponente del error del control −0.57, −0.54 y −0.45 con 2, 3 y 4 grados de libertad; exponente del **coste** −0.97, −0.86 y −0.78.
- **Obstáculos 2D** (Fig. 12, izquierda): −0.58, −0.26 y −0.22 con 1, 5 y 10 obstáculos.
- **Laberintos** (Fig. 12, derecha): pérdida por choque −1.42, −1.21 y −0.51 al crecer el tamaño.
- Los autores dicen que no recuperan limpiamente el exponente teórico y lo atribuyen en parte al error de optimización de Adam (§6.5).
- Con instancias baratas, proponen generar muestras nuevas en cada batch; para ellos cambia la constante, no el exponente (§2.2).

## Ventajas
- Es la referencia más cercana que hemos encontrado a «ley de escala con pérdida por objetivo y un solo pase», que la síntesis de L3 daba por no encontrada.
- El coste decae más deprisa que el error de la solución: lo que se optimiza es lo que se puntúa.

## Desventajas y límites
- Entre 25 y unos 4,000 ejemplos (ejes de las Fig. 11 y 12), problemas pequeños y pocas curvas. No hay intervalos en las pendientes.
- La teoría supone una solución regular respecto a la instancia. Con varias familias de soluciones puede haber saltos, y ese supuesto falla.

## Relación con nuestro proyecto
(Inferencia y medida nuestras.)
- **Medida propia** (`orbita.py`, fixed): la distancia de una frontera de validación a la más cercana de entrenamiento va como N^−0.137 entre 181 y 5,808 fronteras. Eso es una dimensión
  efectiva de ~7, no de 90 coeficientes. Pasar de 5,808 a 33,000 fronteras del mismo tipo la reduce a ×0.79.
- Si el error fuese proporcional a esa distancia, ×5.7 fronteras daría ×0.79 de error; si fuese cuadrático, ×0.62. Es decir, **entre un 20 y un 40 % menos, no la mitad con seguridad**. Es una cuenta
  de orden de magnitud: los requisitos añaden dimensiones y ε_max no es un error medio.
- En validación, la correlación parcial de rangos entre la distancia (a la 5.ª vecina) y ε/objetivo, a igual objetivo, es 0.66; en filas de entrenamiento, con las *otras* fronteras, 0.42. La
  distancia marca a la vez dificultad y falta de cobertura. La diferencia entre ambas apunta a la segunda, sin probarla.
- Es puro y no cambia el ONNX.

## Idea accionable
Curva de aprendizaje propia antes de apostar por volumen: entrenar la receta con 1/4, 1/2 y todas las fronteras, a iguales pasos (1 seed, 2 × 75 min; la de «todas» ya existe).
- **Métrica:** pendiente log–log de la mediana de ε/objetivo en sanos de `val-full` y strict.
- **Qué decide:** pendiente de −0.2 o menos inclinada → el volumen solo no llega a la mitad; hay que elegir mejor las fronteras o cambiar el sesgo de la red. Pendiente de −0.4 o más inclinada → E2 de L3 va primero.
- **La descartaría:** si con 1/4 de las fronteras el resultado cae dentro de 3 puntos, el límite no es la cobertura.
