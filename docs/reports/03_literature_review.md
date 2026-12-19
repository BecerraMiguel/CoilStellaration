# Fase 3 — Síntesis de literatura y decisiones para la Fase 5

Documento técnico. La versión explicada, para leer primero, es `03_fase3_informe.pdf`. Fichas y síntesis por bloque: `docs/literature/`.
Diagnósticos: `figures/fase3/numbers_diagnostics.json`, con criterios fijados antes en `03_diagnosticos_criterios.md`.
Convenciones: las claves como `zhang2022generalization` están en `docs/literature/references.bib`; «sanos» = objetivos no degenerados; salvo que se diga otra cosa, todo se mide en `val-full`.

## 1. Respuestas a las cinco preguntas

### 1.1 ¿Qué técnicas bajan ε en una red de un solo pase?
**Primero, las que hacen que la red funcione fuera de las filas con las que se entrenó.** Es el límite medido (E6): con el mismo modelo, strict es del 66.2 % en filas de entrenamiento y del 31.7 % en
validación; en `tight`, 48.8 % frente a 7.8 %. La mediana de ε está en 0.83 veces el objetivo en las primeras y en 1.41 en las segundas.

**Qué no separa E6.** Una fila de entrenamiento no solo tiene la frontera ya vista: la red la ha visto unas 95 veces con el mismo requisito y, en los 3,000 pasos de MSE y en el ancla, con su bobina de referencia. X0b separa el requisito de la frontera.

**E7 (pedido por el revisor, exploratorio): la red tampoco resuelve las mezclas con las que se entrena.** En 400 mezclas nuevas hechas con la fórmula de la receta, strict es del 30.0 % [25.7, 34.5], como en validación. Quitando las que se cruzan, 32.2 %. Con mezclas
suaves (peso < 0.2 y mismo sentido de θ), 48.8 % (n = 86). Es decir, la red resuelve lo que ve repetido, no lo que ve una sola vez, aunque la mitad de cada batch sean entradas de ese tipo. Hay dos explicaciones y tienen remedios distintos:
- los requisitos heredados son inalcanzables en muchas mezclas → hay que arreglar los datos (X3);
- la red no llega a aprender esa distribución → capacidad, optimizador o más pasos (oleada 4).

X0a las separa, y por eso va lo primero.

- La pérdida física no necesita etiquetas, así que se puede entrenar con entradas nuevas. En inferencia amortizada, mezclar a medias entradas reales y sintéticas ganó a usar solo unas u otras
  (`zhang2022generalization`, Fig. 4; mejoras pequeñas, en imágenes).
- Con pérdida por objetivo y un solo pase, el coste baja como una potencia del número de instancias, más despacio cuanto más complejo es el problema (`xu2025amortized`, Fig. 11; ≤ 4,000 ejemplos, sin recuperar limpiamente el exponente teórico).
- Exponentes muy altos en la pérdida para atacar el máximo están desaconsejados: L8 dio 53.6 % de error frente a 3.5 % con L2. Uno moderado no: L4 dio 2.4 %, el mejor de la tabla (`wang2022l2`, Tabla 2; una ecuación de 100 dimensiones).
- Un Lagrangiano aumentado aporta poco aquí: su ventaja aparece cuando un objetivo tira hacia fuera de las restricciones, y nuestra receta casi no lo tiene (inferencia, síntesis L3).

No hay ninguna técnica con evidencia suficiente para prometer ε a la mitad. Ningún trabajo leído cubre a la vez un solo pase, pérdida física con hinges y un máximo como métrica.

### 1.2 ¿Aporta una FNO en un modelo puro?
**Puede aportar como codificador de la frontera. No como pieza central.** Se prueba en la Fase 5, detrás de un control más simple.

- Lo que encaja bien con una FNO es el mapa corriente → B·n. La premisa se cumple en nuestras fronteras (E1b): el 84 % de la energía del operador está en la diagonal de Fourier a la distancia d_CP
  objetivo. Pero un modelo puro **no evalúa ese operador en inferencia**. Ese uso es Track B.
- Como codificador, no añade información: la frontera son 81 números que varían y evaluarla en una malla es una operación lineal. Añade un sesgo (pesos compartidos sobre el toro) y funciones no lineales ya hechas (normal, área).
  La evidencia favorable es indirecta: con salida vectorial y ≤ 10,000 datos, 2–3 veces menos error que una red densa con 7–20 parámetros de entrada, y más con 1,000; sin igualar el tamaño de las redes (`huang2024operator`, Fig. 5 y 8).
- Que el límite sea la generalización **sube** el interés de un sesgo estructural, pero no lo demuestra.
- Modos del **codificador**: 8 por eje, porque las entradas no lineales (normal y área) se filtran a 8 modos para evitar aliasing (síntesis L5, §2). Modos de un **corrector** híbrido: 8 recogen el 90 % de la energía del error actual (E1a), y harían falta
  12 o más para llegar a la calidad de la referencia.
- No: sobre las bobinas (15 modos por curva, la capa espectral es una matriz por modo), ni con un potencial de corriente intermedio.

### 1.3 ¿Ayudan los módulos por requisito, todos activos?
**Hay un motivo medido para probarlos y evidencia publicada mixta. Se prueban en la Fase 5 contra una red única con los mismos parámetros.** Aportan interpretabilidad aunque la nota empate.

**A favor**
- E3: en los pesos hay conflicto entre campo y geometría. El coseno entre sus gradientes es negativo en 19 de 20 batches (mediana −0.18) y lo causa sobre todo la distancia al plasma (−0.19). PCGrad cambiaría el paso un 30 %.
  Cumple el criterio fijado. Cautelas: solo unas 3 filas de 96 tienen activa la penalización de d_CP, el gradiente de campo de dos batches distintos apenas se parece (coseno 0.08) y la medida usa solo fronteras reales.
- E2: mejorar d_CP un 5 % empeora ε más de un 5 % en uno de cada cuatro casos (p90: +13 %). Con d_CC y κ el efecto es casi nulo.
- Donde falla ε hay más presión geométrica que donde se acierta: las tres penalizaciones están apagadas en el 56 % de los fallos de ε y en el 96 % de los aciertos.
- `kim2026adapters`, el antecedente más cercano: los adaptadores por pérdida son los mejores en convección–difusión (Tabla 2) y en Allen–Cahn (Tabla 1), y segundos en rango medio.

**En contra**
- En el mismo trabajo, con los parámetros igualados no superan a una red más ancha en Helmholtz ni en Burgers (Tabla 27).
- Una suma de pérdidas bien elegida iguala a la cirugía de gradientes en visión, traducción y robótica: sin ponderar pero con regularización estándar en `kurin2022defense`, con pesos ajustados en `xin2022current`. Nuestra receta no regulariza.
- Cuando solo falla ε, en el 80 % de los casos la geometría ya no empuja. Es un condicional favorable a esa lectura: incluye solo casos en los que la geometría se cumple.
- El límite de fondo: sin física en el grafo, el segundo módulo no ve el error real de su instancia. Solo puede corregir el error típico.

**Forma recomendada:** una cadena campo → geometría con pérdida propia por módulo, stop-gradient y una penalización **unilateral**: el módulo geométrico paga si empeora el campo, no si lo mejora. Cuatro cabezas que se suman no sirven: si
son lineales equivalen a una sola capa, y la pérdida final no identifica quién hace qué.

### 1.4 ¿Multimodalidad o precisión?
**No está resuelto. A5 se aplaza por coste, no porque esté refutada.** Con una sola hipótesis la red cumple dos de cada tres filas de entrenamiento: la multimodalidad no le impide *representar* soluciones. Pero puede impedirle
*generalizar*: si la mejor familia de bobinas cambia de golpe entre dos fronteras parecidas, el mapa tiene saltos. E6 no distingue esa causa de la falta de datos.

- El mejor de 6 seeds, elegido por un oráculo, gana 5.4 puntos (30.4 → 35.8 %), por debajo de los 10 de la puerta G4 (E4). Ninguna seed resuelve el 64.2 %.
- Un selector sin física tendría que predecir las métricas con un ~5 % de error para conservar casi toda la ganancia (simulación de L4).
- Seeds de una misma receta no son hipótesis diversas. Un modelo hecho para dar respuestas distintas podría ir mejor.
- Promediar las bobinas de las 3 seeds D-026/D-027 sube S en 0.026 [0.011, 0.037], pero no strict: +0.9 puntos [−1.0, 2.4]. Promediar las 6, de dos versiones de la receta, **baja** strict 3.6 puntos [1.1, 6.4] (900 instancias).
  La varianza entre seeds no es la palanca.

### 1.5 ¿Qué hay fuera de A1–A8?
Nueve candidatas con experimento propuesto o descarte razonado (§3). Las dos primeras salieron de mirar nuestros datos, no de un paper:

1. **N1. Unificar el sentido de θ en la entrada.** El 35 % de las fronteras de entrenamiento recorren la sección al revés. Es la misma superficie con otros coeficientes. La receta puntúa peor en ese grupo
   (S 0.51 frente a 0.63; en strict, 27 frente a 32 %, diferencia no significativa) y, al mezclar sentidos opuestos, el 24 % de las fronteras artificiales tiene secciones que se cruzan a sí mismas (6 % tras unificar).
   **Es en parte otra familia de plasmas** (menor relación de aspecto, otra triangularidad) y también puntúa peor en entrenamiento, así que parte de la diferencia es dificultad.
2. **N2. Fronteras reales sin bobinas.** ConStellaration tiene 75,514 con N_FP = 3 que CoilStellaration no usa; 20,374 pasan los filtros que documenta el paper. Entrenamos con 5,808.
3. **N3. Elegir qué fronteras se entrenan** según el progreso, en vez de al azar.
4. **N4. Regularización explícita.** La receta no tiene decaimiento de pesos ni dropout (el código original tampoco decae: `weight_decay=0.0`).
5. **N5. Optimizador por matrices (SOAP o Muon)** sobre los pesos. **N6. Más profundidad** con los mismos parámetros. **N7. Entrada geométrica** (normal y área en malla) sin FNO. **N8. Separar los logaritmos** de campo y
   geometría en la pérdida. **N9. Módulos en cadena** con penalización unilateral.

## 2. Diagnósticos frente a sus criterios

| # | Criterio fijado antes | Resultado | Lectura |
|---|---|---|---|
| E1a | ¿Más del 50 % de la energía del error en \|m\|, \|n\| ≤ 4? | 65 % en los fallos (referencia DESC: 8 %) | **Error de baja frecuencia**, k_max = 7. Pero la energía no es el máximo: anulando esos modos ε queda en 1.26 veces el objetivo y solo cumple el 31 %; anulando hasta 7, el 81 % |
| E1b | ¿Diagonal ≥ 80 % a d_CP? | 84.0 % (p5–p95: 80–90) en las 54 superficies sin pliegues, de 60 | **Se mantiene** la premisa, para el operador físico |
| E2 | ¿Sobrevive ≥ 50 % del gradiente en las tres métricas al proyectar, con ε < 5 %? | 14 % (d_CC), 7 % (d_CP), 71 % (κ) | **No separables.** El corte (1 % de σ máxima) no estaba fijado; con 10 % sobrevive 64, 34 y 90 %, y el veredicto no cambia, por d_CP |
| E3 | ¿Coseno < −0.1 y PCGrad > 10 %? | −0.19 (d_CP), −0.18 (toda la geometría); 30 % | **Conflicto relevante**, por la distancia al plasma; medida ruidosa |
| E4 | ¿Mejor de 6 ≥ +10 puntos? ¿Promedio ≥ +3? | +5.4; promedio de 3: +0.9 [−1.0, 2.4]; de 6: −3.6 | **G4 no se supera**; promediar tampoco ayuda en strict |
| E5 | ¿Espacio nulo ≥ libre + 10 y ≥ 80 % del conjunto? | 24 fallos. Strict: conjunto 58 %, espacio nulo 25 %, libre 21 %. S: 0.98, 0.91 y 0.45 (inicio 0.48) | **No cumple** el criterio (+4 puntos y 43 % del conjunto). En S, respetar el campo sí es mucho mejor que ignorarlo; corregir todo a la vez gana a las dos |
| E6 | Diferencia train − validación: < 5 ajuste, > 15 generalización | 34.5 puntos | **Generalización**, con los matices de §1.1 |

**Añadidos después de ver E6 (exploratorios).** S baja con la distancia a la frontera de entrenamiento más cercana: 0.75 en el quinto más cercano y 0.49–0.53 en los dos más lejanos, aunque estos tienen menos casos
`tight` (Spearman −0.29 por frontera, p = 3 × 10⁻⁶). Es una asociación: las fronteras raras también pueden ser más difíciles. A igual objetivo, la correlación entre distancia y ε es 0.66 en validación y 0.42 en entrenamiento (síntesis L8): parte es
dificultad y parte, cobertura.

## 3. Matriz de decisión

Notas de 1 a 5 (5 = mejor; en coste, 5 = barato). **Efecto** es un juicio nuestro sobre ε en fronteras nuevas, no una medida. Todas son puras y exportables salvo donde se indica.

| Idea | Origen | Efecto | Evidencia | Coste | Refutable | Decisión |
|---|---|---|---|---|---|---|
| N1 Sentido de θ unificado | L5, verificado | 2–3 | 4 | 4 | 5 | **Oleada 1** |
| Curva de datos (50 % de fronteras) | L2 | – | – | 4 | 5 | **Oleada 1**, decide N2 |
| N2 Fronteras reales sin bobinas | L3 | 3 | 3 | 4 | 4 | **Oleada 2** |
| N4 Regularización | L8 | 2 | 2 | 5 | 5 | **Oleada 2** |
| N3 Cola priorizada | L8 | 3 | 2 | 3 | 4 | Oleada 2, sobre N2 |
| N7 Entrada geométrica sin FNO | L5, L7 | 2 | 2 | 4 | 5 | **Oleada 3**, control de la FNO |
| **Rama F-FNO** | Miguel, L5 | 2–3 | 2 | 3 | 4 | **Oleada 3** |
| N8 Logaritmos separados y peso μ | L6, E3 | 2 | 3 | 4 | 5 | **Oleada 3**, control de los módulos |
| **N9 Módulos en cadena** | Miguel, L6, E3 | 2–3 | 3 | 2 | 4 | **Oleada 3** |
| N5 SOAP o Muon | L8 | 2 | 3 | 3 | 4 | Oleada 4 |
| N6 Profundidad; más pasos (300,000) | L8, L3 | 2 | 2 | 3 | 5 | Oleada 4, con datos nuevos |
| A5 Cabezas y selector | L4 | 2 | 3, en contra | 2 | 4 | Aplazada tras la oleada 2 |
| Decodificador por bobina con atención | L7 | 1–2 | 2 | 2 | 4 | Solo en `variable_shape` |
| A5 Generativo con bobinas DESC | L4 | 1 | 3, en contra | 1 | 3 | Descartado por ahora |
| Aumento por medio periodo o espejo | L7, L8 | 1 | 4, en contra | 4 | 5 | Descartado: copias fuera de la distribución |
| Norma p muy alta, float64, refuerzo | L8 | 1 | 4, en contra | – | – | Descartados |
| Corrector con Biot–Savart en el grafo | Miguel, L5, L6 | 4–5 | 4 | 2 | 4 | **Track B**, trabajo futuro |

## 4. Qué cambia en A1–A8

| Apuesta | Antes | Ahora | Motivo |
|---|---|---|---|
| A1 Métricas en JAX | Hecha | Hecha | – |
| A2 Pérdida física con margen | Base | Base; se revisan el logaritmo común y el peso 300 | E3; `kurin2022defense` |
| A3 Canonicalizar bobinas | Descartada | Descartada; **la entrada sí** (N1) | L5 |
| A4 Datos por física | 2.ª | **1.ª**, sobre todo fronteras nuevas; el reetiquetado sirve para darles requisitos alcanzables | E6; `zhang2022generalization`, `xu2025amortized` |
| A5 Multimodalidad | 1.ª | **Aplazada por coste**; se revisa tras la oleada 2 | E4; `ding2025diffusion` |
| A6 Sesgo físico en la salida | 3.ª | Se mantiene baja; la parte útil pasa a la entrada (N7) | La receta ya estandariza cada coeficiente; L7 |
| A7 Retrieval | Híbrido | Híbrido | `gil2026xcoil` |
| A8 Refinamiento desenrollado | Híbrido | Híbrido; su optimizador puede servir de profesor | `donti2021dc3`, E5 |

## 5. Cartera de experimentos para la Fase 5

Comunes a todos: `fixed_shape`; métrica principal strict en sanos de `val-full`, con S, % que cumple ε y mediana de ε/objetivo. **Como novedad, los mismos números en dos conjuntos fijos más**: 600 filas de entrenamiento y 400 fronteras frescas
que la red no ha visto. Sin ellos no se distingue cerrar la brecha de empeorar en entrenamiento.
1 unidad = 1 seed × ~75 min de T4 (medido con la receta). Una criba de 1 seed solo sirve para abandonar. Éxito = ≥ 3 puntos de strict con 3 seeds e intervalo que excluya el cero.

### Oleada 0. Sin entrenar (~1–2 h de T4, estimado)
- **X0a.** ¿Qué parte de las fronteras mezcladas tiene solución con los requisitos heredados? LM sobre 200 mezclas falladas. Si resuelve menos del 40 %, los requisitos de las mezclas están mal puestos y hay que corregirlos antes de X3.
  Si resuelve más del 80 %, la red no está aprendiendo algo que tiene solución: más pasos, capacidad y optimizador (oleada 4) pasan delante de X3.
- **X0b.** ¿La brecha es de fronteras o de requisitos? Strict en fronteras de entrenamiento con requisitos intermedios entre dos filas de la misma frontera, comprobando con LM que son alcanzables. Más cerca del 66 % → fronteras; más cerca del 32 % → requisitos.

### Oleada 1. Arreglar la entrada y medir el valor de los datos (6 unidades)
- **X1. Sentido de θ unificado** (N1). Control: receta actual, ya entrenada. Coste: 3. Se adopta aunque empate, porque corrige las mezclas imposibles. Igualar el grupo minoritario al resto daría como mucho ~4 puntos, así que superar 3 es difícil.
- **X2. Curva de datos.** X1 con **un cuarto** de las fronteras (con la mitad, el efecto esperado queda en el límite de lo que 3 seeds distinguen). Coste: 3. Se decide por la pendiente de ln(ε/objetivo) frente al número de fronteras: si
  con 4 veces menos fronteras ε sube menos de un 10 %, más fronteras parecidas no son la palanca y N2 baja de prioridad.

### Oleada 2. Cerrar la brecha (hasta 11 unidades)
- **X3. Fronteras reales sin bobinas** (N2). La mitad «inventada» del batch pasa a ser fronteras de ConStellaration con N_FP = 3 y filtros del paper. Requisitos: los de la frontera etiquetada más cercana. Excluidas las de `eval` y nuestra
  validación y sus casi duplicados. Control: X1. Coste: 1 + 2. Abandono: < 3 puntos y < 10 % de reducción del exceso mediano de ε.
- **X4. Regularización** (N4). Decaimiento de 0.01 y 0.1, dropout 0.1. Coste: 3 cribas + 2. Abandono: baja el acierto en entrenamiento sin subir en validación.
- **X5. Cola priorizada** (N3), solo si X3 gana. Control: X3. Coste: 1 + 2.

### Oleada 3. Las dos ideas de arquitectura (23–27 unidades)
Las dos se tratan igual: primero 1 seed por brazo, y 2 más si hay señal.
- **X6. Entrada geométrica sin FNO** (N7): normal y área de la frontera, filtradas a 8 modos, añadidas a la entrada. Coste: 3.
- **X7. Rama F-FNO.** 4 capas, 64 canales, 8 modos por eje, malla 32 × 32 por periodo, ~0.66 M, resumida a 256 números que entran en una ResMLP 768 × 4; total ~7.3 M. Control: la misma red con la convolución espectral
  sustituida por la media de la malla y parámetros igualados. Coste: 2 × 3, a ~110 min por seed (estimado) ≈ 9. Éxito: ≥ 3 puntos sobre ese control **y** sobre el mejor entre X1 y X6.
- **X8. Pérdida sin módulos** (N8). Logaritmos separados y μ ∈ {100, 1000}; más una seed con μ = 0 como indicio de cuánto campo cuesta la geometría. Coste: 3 cribas. La mejor versión es el control de X9.
- **X9. Cadena campo → geometría** (N9): ancho 732, bloques 4 + 1 + 1, 7.36 M. Brazos: con penalización unilateral, y el mismo grafo solo con la pérdida final. Coste: 2 × 3, a 1.3–2 veces el tiempo (estimado) ≈ 8–12. Éxito: ≥ 3 puntos sobre el
  segundo brazo **y** sobre X8. Si empata, queda como versión interpretable, sin decir que mejora.

### Oleada 4. Según resultados
SOAP o Muon (N5), profundidad y más pasos (N6), reetiquetado con `r = g(c)` (la otra mitad de A4) y volver a medir el oráculo de A5 con el mejor modelo. `variable_shape` con decodificador por bobina.

**Presupuesto.** Oleadas 0–3: hasta 40–44 unidades, unas 50–55 h de T4: dos semanas de cuota de Kaggle, sin margen. Se ahorra parte si las cribas descartan brazos.
**Confirmación.** Con tantas comparaciones sobre las mismas 257 fronteras de validación, alguna ganará por azar, y repetir con seeds nuevas no lo corrige. La configuración final se confirma con un único uso contado de `test`, con la lista de modelos fijada antes.

## 6. Antes de usar fronteras externas
Ningún texto del benchmark lo prohíbe ni lo autoriza. La única declaración exigida al enviar es que el modelo no haya visto el split `eval` (`submit.py`, `NO_EVAL_TRAINING_DECLARATION`). Queda sin aclarar si eso cubre fronteras casi
iguales a las de `eval`. Excluirlas por distancia obliga además a leer las fronteras de `eval` para elegir datos, y la declaración habla de «training, tuning or model selection». Propuesta: preguntar ambas cosas en el repositorio de upstream, junto con
la pregunta de reglas pendiente, y declararlo en la ficha del modelo.

## 7. Mejor caso en contra de este plan
1. **Más fronteras pueden rendir poco.** Añadir las 75,514 solo acerca un 14 % (mediana) la frontera más próxima a las de validación. X2 lo mide antes de invertir.
2. **La distancia también es dificultad.** Que S baje lejos de los datos no prueba que acercar datos la suba.
3. **La mezcla de fronteras ya fue un intento de lo mismo** y no dio ventaja clara: 30.3, 33.6 y 32.8 % con 0, 25 y 50 % (1 seed, 20,000 pasos, 512 filas con degeneradas incluidas, ±4 puntos). Con el defecto de θ, eso sí.
4. **Puede haber un techo de precisión.** Los sistemas publicados con más datos siguen puliendo con un optimizador (`gil2026xcoil`), y los autores del benchmark presentan las salidas como puntos de partida.
5. **Aun en entrenamiento falla un tercio**, y la mitad de `tight`. Cerrar toda la brecha no llevaría a resolverlo todo.

## 8. Limitaciones de la revisión
- 58 fichas y 156 referencias comprobadas en título, autor y año. Eso no garantiza que cada cifra esté bien transcrita: un revisor en frío comprobó las que sostienen decisiones (§9 del informe).
- Lectura parcial en varias fichas; cada una lo dice. Sin acceso: NESCOIL (Merkel 1987), Stellaris y el suplemento de Wechsung 2022.
- La búsqueda cubre sobre todo arXiv. «No encontrado» no significa «no existe».
- Casi toda la evidencia viene de otros dominios: imágenes, EDP, redes eléctricas o datos tabulares.
