# Set Transformer: atención sobre conjuntos y semillas de salida (Lee et al., 2019)

- **Referencia:** J. Lee, Y. Lee, J. Kim, A. R. Kosiorek, S. Choi y Y. W. Teh, *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, ICML 2019. arXiv:1810.00825. Clave `lee2019settransformer`.
- **Nivel de lectura:** texto completo del cuerpo (§1–6) y las Tablas 1–4; no leí los apéndices.
- **Apuestas:** cuestiona el decodificador con auto-atención entre bobinas como mejora automática sobre la ResMLP plana; apoya, débilmente, A5 (varias hipótesis por semillas).

## Qué problema resuelve
Las redes de conjuntos con agregado fijo (suma, media, máximo) no modelan interacciones entre elementos. El Set Transformer usa atención para ello y para agregar con pesos aprendidos.

## Cómo lo hace
- **SAB** (bloque de auto-atención de conjunto): atención múltiple entre todos los elementos, coste O(n²). **ISAB**: pasa por `m` puntos inductores aprendidos, coste O(nm) (§3.2, ec. 9).
- **PMA** (agregación por atención con `k` vectores semilla aprendidos): `PMA_k(Z) = MAB(S, rFF(Z))` (ec. 11). Con `k` semillas la salida es un conjunto de `k` elementos; luego se aplica un SAB para
  que las salidas interactúen (ec. 12 y 15). Es un decodificador por consultas aprendidas, el mismo patrón que DETR y Perceiver IO.
- SAB e ISAB son equivariantes a permutaciones; PMA es invariante a las del conjunto de entrada (Propiedad 1 y comentario siguiente).

## Resultados (con sección o tabla)
- Regresión del máximo (Tabla 1): suma 1.90, media 2.13 y **máximo 0.136** de MAE con `rFF + Pooling`; SAB + PMA da 0.209. En este caso el agregado simple gana a la atención.
- Conteo de caracteres únicos (Tabla 2): `rFF + Pooling` 0.438, `SAB + PMA` **0.604** de exactitud.
- **Agrupamiento amortizado** de mezclas gaussianas (Tabla 3, §5.3): una semilla por componente genera sus parámetros. Verosimilitud por dato −1.5145 (SAB + PMA) y −1.5009 (ISAB(16) + PMA) frente a
  −2.0006 (`rFF + Pooling`) y −1.4726 del oráculo; ARI en CIFAR-100: 0.90 y 0.92 frente a 0.56. Los autores atribuyen más mejora a PMA que a SAB (§5.3).
- Clasificación de nubes de puntos (Tabla 4): con 100 puntos ISAB(16) + PMA da 0.845 frente a 0.795 de `rFF + Pooling`; con 5000 puntos pasa a 0.878 frente a 0.893, y la mejor variante es ISAB(16) + Pooling (0.904). Los autores
  atribuyen la pérdida con conjuntos grandes a que ya hay información suficiente y no hace falta modelar interacciones. Los baselines de esa tabla usan aumento de datos y otro optimizador (nota del paper).
- Los experimentos son tareas sintéticas o con rasgos preextraídos (VGG de 512 dimensiones en CIFAR-100); no hay un régimen de pocos miles de entradas distintas ni se mide cuántos ejemplos hacen falta.

## Ventajas
- La salida por semillas permite que cada elemento de salida «mire» el conjunto de entrada con su propia consulta, y que las salidas se coordinen entre sí (SAB posterior).
- ISAB baja el coste y, según los autores, regulariza (§5.3).

## Desventajas y límites
- Gana cuando la tarea necesita **interacciones o selección** entre elementos (conteo, agrupamiento); pierde frente al máximo simple en la tarea que es literalmente un máximo (Tabla 1).
- Todos los experimentos son de **inferencia estadística sobre conjuntos**, no de salidas geométricas con tolerancia del 10⁻³.
- No hay ablación de datos: no dice cuántos ejemplos hacen falta para que la atención compense.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Las semillas de PMA corresponden a «una consulta por bobina». En `fixed_shape` las 5 consultas serían 5 ranuras ordenadas: cada una es un vector aprendido y distinto, equivalente a los 5 bloques de
  salida de la última capa lineal de nuestra ResMLP (768 → 230, pesos distintos por ranura). Lo nuevo sería (i) atención cruzada a tokens de los modos de la frontera y (ii) auto-atención entre ranuras.
- El punto (ii) coincide con un hecho físico: las bobinas deben **repartirse** (d_CC) y el campo es la suma de todas. Pero también la ResMLP plana ve todas las ranuras a la vez en su capa oculta de 768.
- En `variable_shape` la semilla `i` con posición `i/N_C` y N_FP como rasgo compartiría pesos entre los 17 pares (N_FP, N_C); es el sitio con más argumento a favor.
- Puro, exportable a ONNX (atención con `MatMul` y `Softmax`; tamaño ≪ 50 MiB).

## Idea accionable
Un decodificador de 5 semillas con atención cruzada a 45 tokens de modos `(m, n)` (valor = `r_cos`, `z_sin`) y una capa de auto-atención entre ranuras, **con el mismo número de parámetros** que la ResMLP
(7.3 M) y la misma receta. Ver `_sintesis.md`, E-S2. Se descartaría con menos de 3 puntos de strict en sanos de diferencia, en cualquier dirección, a 3 seeds.
