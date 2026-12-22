# El hueco de amortización (Cremer et al., 2018)

- **Referencia:** C. Cremer, X. Li y D. Duvenaud, *Inference Suboptimality in Variational Autoencoders*, ICML 2018. arXiv:1801.03558. Clave `cremer2018inference`.
- **Nivel de lectura:** texto completo (artículo y apéndices principales).
- **Apuestas:** apoya el diagnóstico previo a cualquier apuesta; apoya aumentar capacidad solo con más datos; relacionada con A2 y A4.

## Qué problema resuelve
En un VAE, una red (el codificador) predice de una vez los parámetros que se podrían optimizar para cada dato. El paper pregunta cuánto se pierde por ello y
por qué, y separa la pérdida total en dos:
- **Hueco de aproximación:** lo que falta aunque se optimice cada dato por separado, porque la familia de soluciones es limitada.
- **Hueco de amortización:** lo que se pierde por usar una red compartida en vez de optimizar cada dato (Tabla 1, ec. 8).

## Cómo lo hace
- Entrena VAE en MNIST, Fashion-MNIST y 3-BIT CIFAR y, con el modelo fijo, optimiza los parámetros de cada dato con Adam hasta que deja de mejorar (§3.4).
- Repite con codificadores mayores, con familias más expresivas y mide los huecos en entrenamiento y validación a lo largo de las épocas (§5.5).

## Resultados (con sección o tabla)
- **El hueco de amortización pesa más cuanto más difícil es el dataset** (Tabla 2, familia gaussiana, en nats): MNIST 1.34 frente a 1.43 de aproximación; Fashion 4.22
  frente a 3.06; CIFAR 37.47 frente a 14.75.
- **Un codificador mayor lo reduce** (Tabla 3, izquierda): 1.34 → 1.11 en MNIST y 4.22 → 3.09 en Fashion; con la familia flexible, 1.41 → 0.75 y 4.66 → 3.76. Son huecos medidos
  en **entrenamiento**.
- **Con codificador lineal** el hueco sube a 43.22 y baja a ~13 al añadir los parámetros de una familia flexible (Tabla 4): lo que ayuda es la capacidad añadida.
- **En validación, el codificador se sobreajusta** más que el decodificador en todos los modelos, y el codificador grande queda peor que la alternativa flexible (Fig. 3 y §5.5.1).

## Ventajas
- Definición operativa: el hueco se mide comparando con la optimización por instancia.
- Separa «la red no puede» de «la red no generaliza», que es justo lo que necesitamos.

## Desventajas y límites
- Es inferencia variacional: el objetivo lo aprende otra red que se adapta al codificador (§5.4). El nuestro es física fija.
- Redes y datasets pequeños; una sola comparación de tamaño, sin ley de escala.
- No estudia la duración del entrenamiento ni restricciones.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Hueco de aproximación ≈ 0.** La referencia DESC está en el mismo espacio de salida (Fourier de orden 7), así que siempre existe una salida factible. Todo nuestro error
  es de amortización.
- Ese hueco se divide en la parte de entrenamiento (capacidad, optimización) y la de generalización. **Nuestros registros apuntan a la segunda.** En el piloto sin fronteras mezcladas, en el
  paso 20,000 la mediana del término de campo en entrenamiento es 0.012, que implica ε ≤ 0.96 del objetivo en la rejilla de entrenamiento, y en validación la mediana
  es 1.77 veces el objetivo. Con 50 % de mezcla y 100,000 pasos: 0.001–0.004 frente a 1.19–1.30 (6 entrenamientos; `log.jsonl` en `outputs/`, solo en local).
- Aviso: son medianas sobre batches, con rejilla gruesa y mezclando filas etiquetadas y fronteras inventadas. No es una medida limpia; E1 la hace.

## Idea accionable
Repetir la Fig. 3 del paper con nuestros checkpoints: strict en sanos y mediana de ε/objetivo en (a) filas de entrenamiento, (b) fronteras mezcladas y (c) validación.
- **Coste:** ~1 h de T4, sin entrenar nada.
- **Control:** las tres seeds, mismo evaluador y mismo número de instancias sanas por estrato.
- **Interpretación:** strict de entrenamiento ≥ 2 × validación → priorizar datos (Zhang et al.). Si son parecidos → priorizar capacidad y optimización.
