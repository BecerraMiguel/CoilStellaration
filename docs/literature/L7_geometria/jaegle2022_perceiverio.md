# Perceiver IO: salidas por consultas y atención cruzada (Jaegle et al., 2022)

- **Referencia:** A. Jaegle et al., *Perceiver IO: A General Architecture for Structured Inputs & Outputs*, ICLR 2022. arXiv:2107.14795. Clave `jaegle2022perceiverio`.
- **Nivel de lectura:** §1–4 (arquitectura, decodificación por consultas, flujo óptico, autocodificación multimodal) y la discusión final; apéndices por encima.
- **Apuestas:** cuestiona que un decodificador por consultas mejore la generalización con pocas fronteras; apoya como mucho una variante de A6 (sesgo de estructura).

## Qué problema resuelve
El Perceiver original codifica entradas arbitrarias en un arreglo latente pequeño, pero solo daba una etiqueta. Perceiver IO añade un **decodificador**: cada elemento de la salida se obtiene
con una consulta propia que atiende al latente por atención cruzada.

## Cómo lo hace
- Lectura (atención cruzada de un latente aprendido a las entradas), procesamiento (autoatención sobre el latente) y escritura (§2). Coste lineal en el tamaño de entrada y de salida, independiente entre sí.
- Las consultas pueden ser aprendidas, de posición o función de la entrada, y se **construyen concatenando o sumando rasgos específicos de cada salida** (p. ej. coordenadas xy más un vector de tarea; §3.2, Fig. 3).
- Admite salidas de forma arbitraria, incluidos conjuntos simbólicos sin orden (Fig. 1, StarCraft II).

## Resultados (con sección o tabla)
- Flujo óptico (Tabla 3): EPE 1.81 (Sintel.clean), 2.42 (Sintel.final) y 4.98 (KITTI) frente a 1.95, 2.57 y 4.23 de RAFT; entrenado con AutoFlow y reutilizando su aumento de datos, ajustado para RAFT.
- Lenguaje (Tabla 1) sin tokenizar, multitarea (Tabla 2) y autocodificación audio-vídeo-etiqueta (Tabla 4: PSNR de vídeo 23–24 dB).
- No hay ablación de tamaño de datos. Todas las tareas usan conjuntos grandes (preentrenamiento sobre texto, secuencias de vídeo).

## Ventajas
- Un solo patrón sirve para salidas de forma y tamaño distintos: encaja con 4–8 bobinas y N_FP variable.
- Las consultas pueden llevar **información física explícita** (aquí: posición toroidal esperada de la ranura, `i/N_C`, rasgos de Fourier de ese ángulo).

## Desventajas y límites
- El paper no estudia regímenes de pocos datos ni salidas con precisión del 10⁻³; sus métricas toleran errores de píxel.
- Pide codificar todas las entradas a la vez (limitación declarada en la discusión) y suele necesitar mucho entrenamiento; el propio DETR (carion2020detr, solo leído en parte) reporta 300–500 épocas y problemas de optimización.
- Una consulta no añade capacidad por sí misma: la expresividad la da el procesador latente. Con nuestras 94 entradas el «cuello» de 94 → 768 ya es mayor que cualquier latente típico.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Nuestra ResMLP ya hace «una consulta por bobina»: la capa final 768 → 230 tiene un bloque de pesos distinto por ranura, sobre un tronco común. Lo que Perceiver IO añadiría es **atención cruzada a tokens de modos**
  (45+45 coeficientes de la frontera, cada uno con su (m, n)) en lugar de una proyección densa. Una capa densa ya puede calcular cualquier combinación lineal de modos, incluida la sección
  `R(θ, φ_i) = Σ r_cos·cos(mθ − N n φ_i)` en el ángulo de la ranura; la atención solo cambia el sesgo de aprendizaje, no la clase de funciones al nivel de una capa.
- **Qué podría ayudar a generalizar:** rasgos de sección transversal a la altura toroidal de cada ranura como entrada compartida entre ranuras. Eso es una transformación lineal fija de la frontera: se puede probar en la ResMLP sin atención (E-S1 en `_sintesis.md`).
- Con 5,808 fronteras distintas y E6 = 66 % frente a 32 % en strict sano (medido por el coordinador: límite de generalización), la atención aporta más parámetros por dato, no más datos.
- Puro y exportable a ONNX (MatMul y Softmax).

## Idea accionable
Cross-attention de 5 consultas (posición de ranura + Fourier de φ_i) a 90 tokens de modos, con los mismos 7.3 M de parámetros que la receta. Control: ResMLP actual. Se descarta si no mejora strict en sanos en ≥ 3 puntos en `val-full`, 3 seeds.
