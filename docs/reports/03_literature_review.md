# Fase 3 — Síntesis de literatura y decisiones para la Fase 5

Documento técnico. La versión explicada, para leer primero, es `03_fase3_informe.pdf`. Fichas y síntesis por bloque: `docs/literature/`.
Diagnósticos: `figures/fase3/numbers_diagnostics.json`, con criterios fijados antes en `03_diagnosticos_criterios.md`.
**Revisión del 2026-12-19 (D-036).** Miguel retira la propuesta D-035. La Fase 5 pasa a ser una **comparación de arquitecturas, solo con datos oficiales y sin mezclas** (§3–§6). Las redes, con diagramas y tamaños, están en `03b_catalogo_arquitecturas.pdf`.
**Revisión del 2026-12-21 (D-038, D-039).** La comparación se entrena con `variable_shape` (catálogo adaptado: `03b_catalogo_arquitecturas_v2.pdf`) y solo con ejemplos físicamente correctos (`03c_datos_entrenamiento.md`). Las fichas citadas abajo son las de la versión 2.
Convenciones: las claves como `zhang2022generalization` están en `docs/literature/references.bib`; «sanos» = objetivos no degenerados; salvo que se diga otra cosa, todo se mide en `val-full`.

## 1. Respuestas a las cinco preguntas

### 1.1 ¿Qué técnicas bajan ε en una red de un solo pase?
**Primero, las que hacen que la red funcione fuera de las filas con las que se entrenó.** Es el límite medido (E6): con el mismo modelo, strict es del 66.2 % en filas de entrenamiento y del 31.7 % en
validación; en `tight`, 48.8 % frente a 7.8 %. La mediana de ε está en 0.83 veces el objetivo en las primeras y en 1.41 en las segundas.

**Qué no separa E6.** Una fila de entrenamiento no solo tiene la frontera ya vista: la red la ha visto unas 95 veces con el mismo requisito y, en los 3,000 pasos de MSE y en el ancla, con su bobina de referencia. Separar el requisito de la frontera queda pendiente.

**E7 (pedido por el revisor, exploratorio): la red tampoco resuelve las mezclas con las que se entrena.** En 400 mezclas nuevas hechas con la fórmula de la receta, strict es del 30.0 % [25.7, 34.5], como en validación. Quitando las que se cruzan, 32.2 %. Con mezclas
suaves (peso < 0.2 y mismo sentido de θ), 48.8 % (n = 86). Es decir, la red resuelve lo que ve repetido, no lo que ve una sola vez, aunque la mitad de cada batch sean entradas de ese tipo. Hay dos explicaciones y tienen remedios distintos:
- los requisitos heredados son inalcanzables en muchas mezclas;
- la red no llega a aprender esa distribución.

Sin mezclas en la Fase 5 ya no hace falta decidir entre las dos. Queda abierta para cuando se quiera ampliar datos.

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

Notas de 1 a 5 (5 = mejor; en coste, 5 = barato). **Efecto** es un juicio nuestro sobre ε en fronteras nuevas, no una medida. La columna «Ficha» remite al catálogo.

### 3.1 Arquitecturas

| Arquitectura | Ficha | Efecto | Evidencia | Coste | Decisión |
|---|---|---|---|---|---|
| ResMLP 768 × 6 con máscara | 1 | – | 5, propia | 5 | **Control**, 3 seeds en `variable_shape` y 3 solo en `fixed_shape` |
| ResMLP por bobina (PerCoil) | 1 | 2 | 2 | 4 | **Primera ronda** |
| ResMLP 384 × 24 | 1 | 2 | 2 | 4 | **Primera ronda** |
| Rama F-FNO pura (Miguel, L5) | 2 | 2–3 | 2 | 3 | **Primera ronda**, con su control sin ondas |
| F-FNO + Biot–Savart (Miguel, L5, L6) | 3 | 4–5 | 4 | 2 | **Primera ronda, tabla aparte** (Track B), con su control sin F-FNO |
| Módulos en cadena (Miguel, L6, E3) | 4 | 2–3 | 3 | 3 | **Primera ronda**; su control sin pérdidas por módulo, si llega a la final |
| Transformer por bobina (L7) | 5 | 2 | 2 | 3 | **Primera ronda** |
| Cuatro cabezas y selector (L4) | 6 | 2 | 3, en contra | 4 | **Primera ronda**, 1 seed; sigue si el oráculo gana ≥ 10 puntos |
| *Flow matching* (L4) | 7 | 1 | 3, en contra | 5 | **Primera ronda**; también es el profesor de la siguiente |
| Un paso con pérdida física (L4) | 8 | 2–3 | 3 | 3 | **Primera ronda** |
| Transolver, DeepONet (L5) | 9, 10 | 1–2 | 2 | 1 / 5 | Reserva |
| Recurrente (L8) | 11 | 2 | 2, mixta | 4 | Primera de la reserva, si gana la profunda |
| cVAE, cGAN, flujo normalizante (L9) | 12–14 | 1 | 3, en contra | 4 | No |
| Grafos, KAN, Mamba (L9) | 15–17 | 1–2 | 2, en contra | 2–3 | No |

### 3.2 Lo que no es arquitectura

| Idea | Decisión |
|---|---|
| N1. Sentido de θ unificado | **Sí, en todas.** Transformación exacta de la entrada |
| Fronteras mezcladas (*fresh*, 50 % en la Fase 2) | **Fuera.** Nunca se comprobó su física y el 24 % se cruza |
| N2. Fronteras de ConStellaration sin bobinas | **Aparcada** por decisión de Miguel: solo datos oficiales por ahora |
| N3. Cola priorizada | Aparcada: dependía de N2 |
| N4 Regularización, N5 SOAP o Muon, N8 logaritmos separados | Después, sobre la red ganadora |
| Curva de datos (menos fronteras oficiales) | Después, sobre la red ganadora: dice cuánto valdría ampliar |
| Aumento por simetrías, norma p muy alta, float64, refuerzo | Descartados (síntesis L7 y L8) |

## 4. Qué cambia en A1–A8

| Apuesta | Ahora | Motivo |
|---|---|---|
| A1 Métricas en JAX | Hecha | – |
| A2 Pérdida física con margen | Base común de todas las redes | – |
| A3 Canonicalizar bobinas | Descartada; **la entrada sí** (θ) | L5 |
| A4 Datos por física | **Aparcada** en lo que añade plasmas | D-036: solo datos oficiales |
| A5 Multimodalidad | Entra en la comparación (fichas 6, 7 y 8) | Miguel quiere comparar familias aunque cueste más GPU |
| A6 Sesgo físico en la salida | Baja | L7 |
| A7 Retrieval | Híbrido, trabajo futuro | `gil2026xcoil` |
| A8 Refinamiento desenrollado | Una versión corta, la ficha 3, para medir cuánto vale ver la física | E5; D-036 |

## 5. Plan de la Fase 5: comparación de arquitecturas

### 5.1 Protocolo común
- **Datos (D-038, D-039, D-040):** nuestro train de `variable_shape` sin filas degeneradas, sin bobinas de referencia dentro del plasma, sin fronteras con punta y sin bobinas de referencia que no rodean el plasma: **125,125 filas de 11,620 fronteras**. `fresh: 0`. Sin datos externos ni inventados. Detalle y desglose por celda en `03c_datos_entrenamiento.md`.
- **Excepción:** el control (ResMLP con máscara) se entrena también solo con la celda 3,5 (`fixed_shape`; 41,464 filas, 4,859 fronteras), para medir cuánto aportan las demás celdas.
- **Entrada** (aprobado el 2026-12-20): si la sección se recorre en sentido antihorario, se aplica `r_cos[m,n] → r_cos[m,−n]`, `z_sin[m,n] → −z_sin[m,−n]` (m ≥ 1). En `variable_shape` se decide con el área con signo; el signo de `z_sin[1,0]` falla en 118 fronteras. Las bobinas no cambian.
- **Salida:** 8 ranuras × 46 con máscara para N_C < 8; la pérdida física solo usa las N_C reales; cada ranura recibe su posición (i + 0.5)/N_C.
- **Batches de una sola celda (N_FP, N_C)**, elegidas en proporción a sus filas. Coste físico medio por paso: 1.20 veces el de `fixed_shape` (∝ N_FP · N_C²).
- **Presupuesto:** parámetros de la ficha (7.2–7.5 M), 3,000 pasos de MSE y 100,000 de física, batch 96, misma pérdida (`configs/fase5/loss.yaml`, D-044 a D-048; `04_fase4_informe.md`) y misma selección de checkpoint. Excepción: la ficha 7 no usa pérdida física.
- **Ajuste igual para todas:** dos tasas de aprendizaje a 20,000 pasos, 1 seed.
- **Medidas:** en las filas correctas de nuestra validación de `variable_shape` (6,971), en total, por N_FP y en la celda 3,5 (2,293): strict, S, % que cumple ε y mediana de ε/objetivo, con bootstrap de fronteras. También en todas las filas (como puntúa el benchmark), en 600 filas fijas de entrenamiento (brecha), tiempo y bobinas que cruzan el plasma u otra bobina.

### 5.2 Etapas
1 unidad = 1 seed × ~75 min de T4 en `fixed_shape` (medido); en `variable_shape`, ~1.19 unidades (estimado).

**Auditoría física de los datos.** Conteo completo en `03c_datos_entrenamiento.md` (`scripts/fase3/count_training_data.py`). En nuestro train de `variable_shape`: 21,050 filas degeneradas, 19,553 con bobinas de referencia dentro del plasma (233 de ellas sanas) y 490 filas de 70 fronteras con punta (97 cortes; la primera versión, con 24, encontraba 39). Cuarta comprobación, pendiente de decisión: 1,257 filas correctas tienen alguna bobina que no rodea el plasma. Los objetivos recalculados coinciden con el dataset (4 × 10⁻⁵, 200 filas de `fixed_shape`).
**Decisión de Miguel (D-039, 2026-12-21):** se entrena solo con las filas que pasan las tres comprobaciones.

**Etapa 0. Preparación (~3–4 unidades).** Filtro de datos, θ, batches por celda y salida con máscara en el entrenamiento, la evaluación y el ONNX, con sus tests. Interfaz común para las redes. Prueba de cordura: cada red ajusta 64 filas; tiempo y memoria por paso.

**Etapa 1. El control de dos maneras (~6.5–7 unidades).** ResMLP con máscara, 3 seeds con `variable_shape` y 3 solo con `fixed_shape`, con los mismos pasos. Se comparan en la celda 3,5; la de `variable_shape`, también en todas las celdas. La de `fixed_shape` no se evalúa fuera de su celda: nunca la vio. **Mide la aportación de las otras celdas a igual cómputo:** con los mismos pasos, la red de `variable_shape` ve cada fila de la celda 3,5 unas 76 veces y la otra unas 230. Opcional: una seed de `variable_shape` con el triple de pasos (~3.6 unidades).

**Etapa 2. Ajuste (~4–5 unidades).** Dos tasas por red.

**Etapa 3. Primera ronda (20–27 unidades), en `variable_shape`.**

| Brazo | Seeds | Unidades |
|---|---|---|
| Ficha 1, 384 × 24 | 1 | 1.2 |
| Ficha 1, por bobina | 1 | 1.4–2.4 |
| Ficha 2, y su control sin ondas | 1 + 1 | 3–4 |
| Ficha 4 | 1 | 1.5–2.4 |
| Ficha 5 | 1 | 1.8–2.4 |
| Ficha 6 (física de las 4 propuestas en cada paso) | 1 | 4–5 |
| Ficha 7 | 1 | 0.4–0.6 |
| Ficha 8 | 1 | 1.4–1.8 |
| Ficha 3 y su control sin F-FNO (tabla aparte) | 1 + 1 | 5–7 |
| **LÁMINA-P** (añadida el 2026-12-22, D-043; `03d_arquitectura_lamina.md`) | 1 | 5–7 |

LÁMINA-P no está en los totales de este apartado. Suma unas 7–10 unidades: 5–7 aquí y 2–3 en la etapa 2 (estimado con el coste por paso del piloto). El total pasa a **51–71 unidades, 64–89 h de T4**. Si llega a la final, sus tres seeds cuestan 15–21. Faltan por decidir sus controles (`03d`, §7).

**Etapa 4. Final (11–18 unidades).** Tres seeds **nuevas** para cada una de las tres mejores puras, ordenadas por S y mediana de ε/objetivo; la seed de la criba no entra en la comparación decisiva (evita el sesgo de elegir por suerte justo en el umbral). Si están los módulos, se añade su control.

**Etapa 5. Confirmación.** Lista fijada antes, un único uso contado de `test`, finalistas con DESC. Tabla pura e híbrida por separado.

**Total: 44–61 unidades, 55–76 h de T4.** Sin contar la compilación de la física para las 17 celdas, que mide la etapa 0.

### 5.3 Criterios
- Con 1 seed solo se descarta; no se declara ninguna mejora. La seed de la criba no cuenta en la comparación final.
- Éxito: ≥ 3 puntos de strict sobre el control, con 3 seeds e intervalo que excluya el cero, **y** sobre el control propio de la red.
- Si ninguna lo logra, se informa así: con estos datos y esta pérdida, la arquitectura no es el límite.
- La ficha 1 sin mezclas se compara además con la receta de la Fase 2. Mide el coste de quitarlas; no decide si se quitan.
- Se informa también por N_FP: una red puede ganar en conjunto y perder en las celdas con pocas filas.

### 5.4 Qué ha sido de los experimentos X0–X9

| Antes | Ahora |
|---|---|
| X0a, X0b, X3, X5 | Aparcados: eran sobre mezclas, requisitos o plasmas externos |
| X1 θ unificado | Parte de la etapa 0, sin experimento propio |
| X2 curva de datos, X4 regularización, X8 pérdida | Después, sobre la red ganadora |
| X6 entrada geométrica | Queda cubierto por el control sin ondas de la ficha 2 |
| X7 rama F-FNO, X9 módulos | Fichas 2 y 4 |

## 6. Fronteras externas (aparcado)
ConStellaration tiene 75,514 fronteras con N_FP = 3 que CoilStellaration no usa. Miguel decidió el 2026-12-19 no usarlas por ahora. Si se reabre: comprobar antes su física, excluir las de `eval` y validación y sus casi iguales, y preguntar a Proxima,
porque ningún texto del benchmark lo prohíbe ni lo autoriza (`submit.py`, `NO_EVAL_TRAINING_DECLARATION`).

## 7. Mejor caso en contra de este plan
1. **El límite medido es de generalización, y cambiar de red no añade datos.** Lo probable es que las diferencias entre puras sean de pocos puntos, cerca de lo que 3 seeds distinguen.
2. **Sin mezclas habrá más sobreajuste.** En la Fase 2 la pérdida de entrenamiento siguió bajando sin que subiera la validación. Aun así, el piloto no mostró ventaja clara de mezclar: 30.3, 33.6 y 32.8 % con 0, 25 y 50 % (1 seed, ±4).
3. **Cribar con 1 seed puede descartar una buena red por azar.** Por eso se ordena por S y ε, menos ruidosos, y se publican todos los números.
4. **Igual presupuesto no es óptimo para todas.** La receta se afinó para una ResMLP. Dos tasas de aprendizaje compensan solo en parte.
5. **Muchas comparaciones sobre 628 fronteras de validación** (257 en la celda 3,5). Alguna ganará por suerte; de ahí la confirmación única en `test`.
6. **Aun en entrenamiento falla un tercio**, y la mitad de `tight`. Cerrar toda la brecha no llevaría a resolverlo todo.

## 8. Limitaciones de la revisión
- 58 fichas y 169 referencias comprobadas en título, autor y año. Eso no garantiza que cada cifra esté bien transcrita: un revisor en frío comprobó las que sostienen decisiones (§9 del informe).
- Lectura parcial en varias fichas; cada una lo dice. Sin acceso: NESCOIL (Merkel 1987), Stellaris y el suplemento de Wechsung 2022.
- La búsqueda cubre sobre todo arXiv. «No encontrado» no significa «no existe».
- Casi toda la evidencia viene de otros dominios: imágenes, EDP, redes eléctricas o datos tabulares.
