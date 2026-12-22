# Deep Sets: funciones sobre conjuntos (Zaheer et al., 2017)

- **Referencia:** M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov y A. J. Smola, *Deep Sets*, NeurIPS 2017. arXiv:1703.06114. Clave `zaheer2017deepsets`.
- **Nivel de lectura:** texto completo de §1–4 y de los apéndices A y B (demostraciones, solo por encima); no leí los apéndices de experimentos.
- **Apuestas:** cuestiona el uso de un decodificador invariante a permutaciones para nuestras bobinas; sin efecto sobre A1–A8 salvo como descarte del enfoque «conjunto».

## Qué problema resuelve
Modelos cuya entrada (o salida) es un conjunto sin orden: la función debe ser invariante (una etiqueta por conjunto) o equivariante (una etiqueta por elemento) a las permutaciones.

## Cómo lo hace
- **Teorema 2 (§2.2):** para un universo numerable, una función de conjuntos es invariante a permutaciones si y solo si se escribe como `ρ(Σ_x φ(x))`. Para el caso no numerable el paper solo demuestra la
  descomposición con conjuntos de tamaño fijo (Teorema 7, apéndice) y conjetura que vale en general; lo dice explícitamente.
- **Lema 3:** una capa lineal `σ(Θx)` sobre `M` elementos es equivariante a permutaciones si y solo si `Θ = λI + γ·11ᵀ`: todos los pesos de la diagonal son iguales y todos los de fuera de la diagonal
  son iguales. Es la capa de DeepSets: cada elemento se procesa igual y se suma un término común de agregado (§3.1).
- Apilar capas equivariantes y terminar con una suma o máximo da la red invariante.

## Resultados (con sección o tabla)
- ModelNet40, nubes de puntos: 90 ± 0.3 % con 5000 puntos y 82 ± 2 % con 100 (Tabla 1, §4.1.3). Estimación de corrimiento al rojo: dispersión 0.023 frente a 0.026 de un MLP y 0.025 del método de referencia
  (Tabla 2, §4.1.4). También recuperación de conceptos de texto (Tabla 3), etiquetado de imágenes (Tablas 4 y 5) y detección de valores atípicos; no revisé sus cifras.
- El paper no compara contra un MLP sobre conjuntos ordenados de forma canónica: sus conjuntos no tienen un orden natural.

## Ventajas
- Garantía de universalidad (con la salvedad del caso continuo) y muy pocos parámetros por elemento.
- Tamaño de conjunto variable sin cambiar la arquitectura: relevante para `variable_shape` (4–8 bobinas).

## Desventajas y límites
- El agregado por suma pierde la **identidad del elemento**: dos bobinas con el mismo contenido y distinta posición reciben lo mismo. Si la posición es información (aquí lo es), hay que
  añadirla como rasgo del elemento, y entonces ya no es invariante.
- La suma no modela interacciones entre pares; esa limitación es la que ataca el Set Transformer (L7, ficha lee2019).
- Los experimentos son de clasificación o regresión de una etiqueta por conjunto, con pérdida convencional. No hay salidas geométricas de precisión submilimétrica.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Nuestras bobinas no son un conjunto sin orden.** Los datos ya las dan ordenadas por ángulo toroidal del centroide y con orientación fija (medido: centroide en [0, π/N_FP] en el 99.8 % de
  4,000 filas de entrenamiento, orientación canónica en el 98.4 %, corriente positiva en más del 99.3 % por ranura). La posición de la ranura es una coordenada física, no una etiqueta arbitraria.
- Una capa de DeepSets sobre las 5 bobinas **tira** exactamente la información que el orden canónico ya regala. Es un sesgo estructural equivocado para `fixed_shape`.
- Lo que sí sirve es la idea de **compartir pesos entre ranuras** (el Lema 3 con λ y γ distintos para cada rasgo), pero eso ya existe: es el `PerCoilMLP` del paper (ranura one-hot y posición normalizada
  como entrada). En el paper, bajo MSE, `PerCoil` (S 0.082, strict 2.5 %) y `Masked` (0.081, 2.2 %) quedan empatados en `variable_shape`; nuestra reproducción de PerCoil da 0.075 y 2.3 % (informe de Fase 2, §4.1).
  Compartir pesos entre ranuras no cambió el resultado bajo ese entrenamiento.
- Puro, exportable a ONNX (sumas y MLP).

## Idea accionable
Ninguna por sí sola: sirve de referencia teórica para decidir qué **no** hacer. Si algún día se prueba un decodificador compartido entre ranuras, el control es la ResMLP plana con los mismos
parámetros y la posición de la ranura como rasgo explícito. Se descartaría si no iguala la plana en objetivos sanos de `fixed_shape`, donde las ranuras tienen distribuciones distintas.
