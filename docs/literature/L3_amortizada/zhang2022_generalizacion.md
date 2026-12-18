# La red amortizada se sobreajusta (Zhang, Hayes y Barber, 2022)

- **Referencia:** M. Zhang, P. Hayes y D. Barber, *Generalization Gap in Amortized Inference*, NeurIPS 2022. arXiv:2205.11640. Clave `zhang2022generalization`.
- **Nivel de lectura:** §1–4, §6 y conclusiones; la aplicación a compresión y los apéndices, por encima.
- **Apuestas:** apoya con fuerza la parte de A4 de «datos extra por física»; cuestiona ampliar la red sin ampliar los datos.

## Qué problema resuelve
Cremer et al. miden si la red resuelve bien los datos de entrenamiento. Este trabajo mide otra cosa: aunque los resuelva, **puede fallar en datos nuevos**. Lo llama hueco de
generalización de la inferencia amortizada (ec. 10 y 11) y propone cómo reducirlo.

## Cómo lo hace
- **Medida:** toma el modelo entrenado y reentrena solo el codificador sobre los datos de test. La diferencia con el codificador normal es el hueco de generalización (§2.1).
- **Remedio:** como el objetivo se puede evaluar en cualquier entrada, entrena el codificador también en entradas **sintéticas** muestreadas del modelo generativo. La mezcla es
  `α` sintéticas y `1 − α` reales (ec. 21).

## Resultados (con sección o tabla)
- En MNIST, al quitar ese hueco el error de test queda estable: el sobreajuste viene sobre todo del codificador (Fig. 2).
- Si el generador de entradas es perfecto, entrenar con sintéticas gana a entrenar con un conjunto finito de 10,000 (Fig. 3).
- Con un generador imperfecto, **la mezcla α = 0.5 supera a α = 1 (solo sintéticas) y a α = 0 (solo reales)** (Fig. 4, 3 seeds).
- En tres datasets mejora a añadir ruido a las entradas (Tabla 1, bits por dimensión): 0.187 frente a 0.191 del mejor ruido en MNIST binario; 1.513 frente a 1.515; 4.572 frente a 4.591.
  Las diferencias son pequeñas.
- Los autores insisten en que una familia más flexible no reduce este hueco (§2).

## Ventajas
- No necesita etiquetas: solo poder evaluar el objetivo. Es nuestra situación exacta.
- Deja claro que la **calidad** de las entradas sintéticas importa: con entradas irreales, mejor mezclar.

## Desventajas y límites
- Dominio de imágenes, con mejoras de pocos puntos porcentuales.
- No estudia cuántas entradas hacen falta ni cómo interactúa con el tamaño de la red.
- En su caso, cada entrada sintética tiene solución por construcción. En el nuestro, no: depende de los requisitos que se le asignen.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Nuestra receta ya usa α = 0.5 con un generador muy simple: combinar dos fronteras de entrenamiento. El piloto concuerda en dirección: la mediana de ε/objetivo en validación fue 1.77
  sin mezcla y 1.59–1.60 con 25–50 % (1 seed, 20,000 pasos; en strict la diferencia está dentro del error).
- Nos faltan entradas, no etiquetas. El entrenamiento propio de `fixed_shape` tiene **5,808 fronteras distintas**.
- **ConStellaration tiene 75,514 fronteras con N_FP = 3 que CoilStellaration no usa** (recuento nuestro sobre la copia local). Son plasmas reales, sin bobinas. De ellas,
  27,192 caen dentro del rango 1–99 % de las usadas en siete métricas (relación de aspecto, iota, elongación, espejo, L∇B, QI y triangularidad). Quitando casi duplicados quedan unas 17,500 (`_sintesis.md`, §3.1).
- La frontera mezclada hereda los requisitos de una fila de otra frontera. Pueden ser **imposibles** para ella, y entonces su gradiente no enseña nada alcanzable.
- Puro y sin cambios en ONNX: solo cambia el entrenamiento.

## Idea accionable
Sustituir las fronteras mezcladas por fronteras reales sin etiquetar (E2 de la síntesis).
- **Control:** la receta actual, misma red, mismos pasos, misma proporción (50 %).
- **Precaución:** excluir las fronteras de evaluación y de validación propia, también sus casi duplicados (distancia en coeficientes), y confirmar que las reglas admiten entradas externas.
- **La descartaría:** menos de 3 puntos de strict en sanos y menos de un 10 % de reducción del exceso mediano de ε, con 3 seeds en `val-full`.
