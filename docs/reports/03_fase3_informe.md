---
title: "Fase 3 — Literatura, técnicas nuevas y diagnósticos"
subtitle: "Proyecto coilgen · benchmark CoilStellaration"
author: "Claude (Opus 5.5, sesión principal) para Miguel Becerra"
date: "2026-12-19"
---

# Fase 3 — Literatura, técnicas nuevas y diagnósticos

**Proyecto `coilgen` · benchmark CoilStellaration (Proxima Fusion, arXiv:2611.12689)**
Informe para Miguel Becerra · 2026-12-18 · Claude (Opus 5.5), sesión principal y ocho subagentes.
**Revisado el 2026-12-19** tras tus comentarios: catálogo de arquitecturas aparte, Fase 5 rehecha y propuesta D-035 retirada (§8). **Y el 2026-12-21:** la comparación se entrena con `variable_shape` y solo con datos físicamente correctos (D-038, D-039). Catálogo adaptado en `03b_catalogo_arquitecturas_v2.pdf`; datos en `03c_datos_entrenamiento.pdf`.
Fuente versionada de este PDF: `docs/reports/03_fase3_informe.md`. Detalle técnico: `docs/reports/03_literature_review.md` y las fichas de `docs/literature/`.

## Resumen ejecutivo

La Fase 2 dejó una pregunta: ¿qué hace falta para bajar el error de campo de un modelo puro, de un solo pase? Esta fase la ha atacado por dos vías: leer qué se sabe (58 fichas de papers) y medir, sin entrenar nada,
dónde falla nuestra propia red.

1. **El límite de nuestra red es la generalización.** En los ejemplos con los que se entrenó cumple el 66 % de los objetivos sanos. Con plasmas nuevos, el 32 %. En el estrato `tight` la caída es de 49 a 8 %.
   Tampoco resuelve los plasmas inventados con los que practica (30 %).
2. **La Fase 5 será una comparación de arquitecturas** con `variable_shape` (2 a 5 periodos, 4 a 8 bobinas), solo con los datos oficiales y sin plasmas inventados. Todas las redes tendrán el mismo tamaño, los mismos datos y la misma pérdida. El catálogo, con diagramas,
   está en `03b_catalogo_arquitecturas_v2.pdf`: 17 redes, de las que comparamos 8.
3. **Encontramos un defecto en los datos de entrada que se arregla gratis.** El 35 % de los plasmas está descrito con el ángulo θ en sentido contrario. Nuestra receta mezcla plasmas para inventar otros, y por eso el 24 % de los
   inventados tiene formas imposibles. Los inventados se eliminan; el sentido se unificará al empezar la Fase 5 (aprobado el 2026-12-20).
4. **Hay que reentrenar la referencia.** Nuestra mejor red pura (32.3 % en test) se entrenó con la mitad de cada batch inventada y nunca comprobé que esos plasmas fueran válidos. Fue un error mío. La comparación empieza por repetirla solo con plasmas reales.
5. **Uno de cada siete ejemplos oficiales de entrenamiento es físicamente incorrecto.** En `variable_shape`, 21,050 vienen de optimizaciones fracasadas, 19,553 tienen bobinas dentro del plasma y 490 son de plasmas con punta. Decidiste entrenar solo con los correctos y quitar también los que tienen alguna bobina que no rodea el plasma: quedan 125,125 (§3.4).
6. **Tu idea de la FNO: se prueba, como lector de la forma del plasma.** Encaja mejor calculando campos, pero eso metería física en el modelo y dejaría de ser puro. Se compararán las dos versiones: la pura, como lectora del plasma, y
   la que calcula Biot–Savart, en una tabla aparte.
7. **Tu idea de los módulos especializados: se prueba.** Encontramos un conflicto real entre el campo y la distancia al plasma, que le da motivo. La evidencia publicada es mixta: gana en unos problemas y empata en otros con una red
   única del mismo tamaño. Además aporta algo que la nota no mide: poder explicar qué hace cada parte.
8. **Elegir entre varias redes rinde poco.** Con un oráculo perfecto, el mejor de 6 entrenamientos gana 5.4 puntos, por debajo de los 10 que habíamos puesto como puerta.
   Promediar tres redes mejora un poco S, pero no los aciertos completos.
9. **Ninguna técnica leída promete reducir el error a la mitad.** Lo más probable es que las diferencias entre redes puras sean de pocos puntos. Si todas empatan, sabremos que el límite no es la arquitectura.

## 1. En qué consistía la fase

El ROADMAP pedía un mapa del estado del arte que alimentase decisiones, no una bibliografía decorativa. Al aprobar el plan tomaste cuatro decisiones:

- Hacerla entera, con los seis bloques y al menos 30 fichas, sin usar Fable.
- Añadir **diagnósticos propios sin entrenar**, en CPU y solo con nuestro split de validación.
- **Puro primero**: las variantes que calculan física dentro del modelo se estudian y se etiquetan como híbridas.
- Dejar tu documento de propuestas solo en local. Aquí se usan sus ideas de arquitectura, no sus cifras.

Las cinco preguntas que debía contestar:

| Pregunta | Respuesta corta | Dónde |
|---|---|---|
| ¿Qué baja el error de campo en un solo pase? | Primero, generalizar mejor | §3 y §7 |
| ¿Aporta una FNO? | Quizá, como lector del plasma | §4 |
| ¿Ayudan los módulos especializados? | Hay motivo medido; la evidencia publicada es mixta | §5 |
| ¿El problema es que hay varias soluciones válidas? | Sin resolver; entran tres redes en la comparación | §6 |
| ¿Qué no habíamos considerado? | Nueve ideas; dos salen de nuestros datos | §7 |

## 2. Método

### 2.1 Literatura
Ocho subagentes (cinco con Opus y tres con Sonnet), cada uno con un tema y las mismas reglas: nada de memoria, cada cifra con su lugar en el paper, separar lo que dice el paper de lo que inferimos y
presentar el mejor caso en contra de su propia idea.

| Bloque | Tema | Fichas |
|---|---|---|
| L1 | Optimización clásica de bobinas | 9 |
| L2 | Proxima y aprendizaje automático en fusión | 7 |
| L3 | Optimización amortizada (redes que sustituyen a un optimizador) | 7 |
| L4 | Modelos generativos y de varias hipótesis | 7 |
| **L5** | **FNO y operadores neuronales** | 7 |
| **L6** | **Módulos especializados siempre activos** | 8 |
| L7 | Geometría, conjuntos y simetrías | 5 |
| L8 | Exploración abierta | 8 |
| L9 | Otras arquitecturas (VAE, GAN, flujos, grafos, KAN, Mamba), añadido el 2026-12-19 | Una síntesis |

Un programa propio (`scripts/fase3/check_references.py`) compara título, autor y año de cada cita con arXiv y Crossref. Las 169 referencias distintas pasan la comprobación. Después, un **revisor en frío**, que no había
participado, contrastó con la fuente las afirmaciones que sostienen decisiones y recalculó nuestras cifras (§9).

### 2.2 Diagnósticos
Siete medidas sobre la receta de la Fase 2 (seed 1, la confirmada con DESC). **Los criterios de las seis primeras se escribieron y se guardaron en git antes de ejecutar nada** (`03_diagnosticos_criterios.md`), para no acomodar la interpretación al
resultado. Solo usan objetivos sanos de validación, más filas de entrenamiento donde hace falta. El split `test` no se ha tocado.

| | Pregunta | Resultado frente al criterio |
|---|---|---|
| E1 | ¿Qué forma tiene el error de campo? | De baja frecuencia |
| E2 | ¿Se pueden mover las bobinas sin tocar el campo? | No del todo: alejarlas del plasma lo cuesta |
| E3 | ¿Chocan los requisitos al entrenar? | Sí, campo contra distancia al plasma |
| E4 | ¿Ayuda elegir o promediar varias redes? | Elegir, poco. Promediar no sube strict |
| E5 | ¿Funciona corregir por turnos? | Respetar el campo ayuda mucho en S, pero corregir todo a la vez es mejor |
| E6 | ¿La red falla por no aprender o por no generalizar? | Por no generalizar |
| E7 | ¿Resuelve los plasmas inventados? (añadido tras la revisión) | No: igual que en validación |

E6 no estaba en el plan que aprobaste. Lo añadí antes de ejecutar nada porque era barato, y ha resultado ser el más importante.

## 3. El hallazgo principal: la red no generaliza

### 3.1 La medida
Evalué el mismo modelo en 600 ejemplos con los que se entrenó y en los 2,299 de validación, cuyos plasmas no ha visto nunca.

![Izquierda: strict del mismo modelo en plasmas de entrenamiento y en plasmas nuevos. Derecha: en qué porcentaje de casos el error de campo queda por debajo de cada múltiplo del objetivo (línea discontinua: objetivo).](figures/fase3/d2_generalisation.png)

| Objetivos sanos | Plasmas de entrenamiento | Plasmas nuevos |
|---|---|---|
| Strict | 66.2 % [62.0, 70.1] | 31.7 % [28.3, 35.0] |
| S media | 0.920 | 0.609 |
| Cumple el error de campo | 72.3 % | 33.0 % |
| ε mediano respecto al objetivo | 0.83 | 1.41 |

**Qué significa.** Son 34 puntos de diferencia; el criterio fijado de antemano decía «límite de generalización» a partir de 15. La red **sí puede** construir buenas bobinas para los ejemplos que conoce. Lo que no ha aprendido es una regla que
sirva para los demás. Encaja con que todos los entrenamientos fallen en las mismas instancias, si son las que los datos cubren peor.

**Qué no significa.**

- Cerrar la brecha no lo resolvería todo: aun en entrenamiento falla un tercio de los casos y la mitad de los `tight`.
- No prueba que falten plasmas. La red también había visto ~95 veces cada ejemplo con **los mismos requisitos** y, al principio, con su bobina de referencia. Separar esas causas queda pendiente.

**La red tampoco resuelve los plasmas inventados (E7).** La mitad de cada batch son mezclas que no se repiten nunca. En 400 mezclas nuevas acierta el 30 %, como en validación, y el 32 % si se quitan las de forma imposible. Con mezclas muy suaves, casi
iguales a un plasma real, sube al 49 %. O sea: resuelve lo que ha visto muchas veces, no lo que ve una vez. Hay dos explicaciones y piden remedios distintos:

- **Los requisitos son imposibles.** Cada mezcla hereda los de un plasma real y quizá no los puede cumplir. Se arregla con mejores datos.
- **La red no llega a aprenderlo.** Entonces hacen falta más pasos, más capacidad u otro optimizador, y añadir plasmas no bastaría.

Esta medida la pidió el revisor en frío y no tenía criterio fijado antes. Como la Fase 5 no usará plasmas inventados, ya no hace falta decidir entre las dos.

### 3.2 Cuanto más lejos de los datos, peor

![S media de las 6 seeds según la distancia del plasma a su vecino más cercano de entrenamiento (cinco grupos iguales).](figures/fase3/d3_distance.png)

S baja de 0.75 en el grupo más cercano a 0.49–0.53 en los dos más lejanos, aunque estos tienen menos casos `tight`. Es una asociación, no una prueba: los plasmas raros también pueden ser más difíciles. Cuando haya una
red ganadora se medirá cuánto empeora con menos plasmas.

### 3.3 Un defecto en la entrada: el sentido de θ
La superficie del plasma se describe con un ángulo θ que recorre su sección. Se puede recorrer en los dos sentidos: la superficie es **exactamente la misma**, pero los números que recibe la red son otros. En el 35 % de los plasmas
de entrenamiento va al revés que en el resto.

La receta inventa plasmas mezclando los números de dos reales. Si cada uno va en un sentido, la mezcla no tiene forma de plasma:

![Dos plasmas reales con θ en sentidos opuestos (las flechas lo indican), su mezcla actual, que se cruza a sí misma, y la misma mezcla después de unificar el sentido.](figures/fase3/d5_theta_blend.png)

| | Valor |
|---|---|
| Mezclas con alguna sección que se cruza, hoy | 24 % |
| Ídem, si los dos plasmas van en sentidos opuestos | 48 % |
| Ídem, tras unificar el sentido | 6 % |
| S en el grupo minoritario / en el resto | 0.51 / 0.63 (diferencia entre −0.20 y −0.06) |
| Strict, ídem | 27 % / 32 % (diferencia entre −11 y +2 puntos: no demostrada) |
| Strict en filas de entrenamiento, ídem | 60 % / 69 % |

Como la mitad de cada batch son mezclas, alrededor de un 12 % del entrenamiento se gasta en plasmas imposibles. Lo encontró el subagente de las FNO y lo he comprobado con otro código. **Probablemente suba poco la nota**: ese grupo es en
parte otra familia de plasmas (más gruesos, con otra forma) y también va peor en entrenamiento. Igualarlo al resto daría como mucho unos 4 puntos. Aun así es una corrección exacta que cuesta unas líneas.

### 3.4 ¿Son físicamente correctos los datos oficiales?
Tras tu comentario lo comprobé antes de planear ningún entrenamiento (2026-12-19, `scripts/fase3/official_data_audit.py`):

| Comprobación | Resultado |
|---|---|
| Los 4 objetivos, recalculados con nuestra física (200 ejemplos al azar) | Coinciden: error máximo de 4 × 10⁻⁵ |
| Bobinas de referencia que **atraviesan el plasma**, en ejemplos sanos | 0 de 169 |
| Ídem, en ejemplos degenerados | **27 de 31** |
| Ejemplos degenerados en el entrenamiento | 8,520 de 50,451 (17 %) |
| Plasmas cuya sección se cruza a sí misma | 21 de 5,808 (97 ejemplos, solo 3 sanos) |
| Cambio de la superficie al unificar θ | 10⁻¹⁵ m: ninguno |

**Qué significa.** Casi todos los ejemplos *sanos* pasan la comprobación; el conteo completo de abajo encuentra unos pocos que no. Los *degenerados* vienen de optimizaciones de DESC que fracasaron: son oficiales, pero casi todas sus bobinas son imposibles. Los 21 plasmas tienen una punta tan afilada que forma un bucle
minúsculo; en los siete que amplié, de menos del 1 % del tamaño de la sección.

**Conteo completo (2026-12-21).** Revisé después todos los ejemplos, no una muestra. En nuestro train de `variable_shape` hay 147,742: 21,050 degenerados, 19,553 con bobinas dentro del plasma (233 de ellos sanos) y 490 de 70 plasmas con punta (búsqueda afinada tras la revisión independiente). Detalle en
`03c_datos_entrenamiento.pdf`.

**Decisiones (D-039, D-040):** se entrena solo con los ejemplos que pasan las tres comprobaciones (126,434 en `variable_shape`) y que además no tienen ninguna bobina que forme un lazo al lado del plasma en vez de rodearlo (bobinas «de silla», §4.4 del documento de datos): **125,125 de 11,620 plasmas** en `variable_shape` (41,464 de 4,859 en `fixed_shape`). Esas bobinas son física válida, pero otra forma de solución, y sus ejemplos tienen un error de campo tres veces mayor que el resto. En la Fase 2, filtrar no cambió el resultado en objetivos sanos (−0.001 en S, con la ResMLP del
paper). El motivo es no enseñar mala física a la red, no esperar más nota.

### 3.5 Plasmas reales sin usar (aparcado)
ConStellaration tiene **75,514** plasmas con tres periodos que CoilStellaration no usa. No tienen bobinas, pero la pérdida física no las necesita. **No los usaremos por ahora**: has decidido concentrarnos en los datos oficiales. Queda anotado para cuando
toque ampliar. Antes habría que comprobar su física, inventarles requisitos alcanzables y preguntar a Proxima.

## 4. Tu idea 1: Fourier Neural Operators

### 4.1 Qué es y dónde encaja
Una FNO trabaja con funciones sobre un dominio periódico: pasa a Fourier, multiplica cada frecuencia por un peso aprendido y vuelve. Es buena opción cuando la operación física «casi no mezcla frecuencias».

**Comprobamos esa premisa y se cumple.** En el operador que lleva corrientes sobre una superficie al error de campo en el plasma, el 84 % de la energía no cambia de frecuencia, a la distancia que pide cada instancia (60 plasmas; en 6 la
superficie se pliega y no cuentan).

**La pega.** Ese operador convierte corrientes en campo. Un modelo puro no lo calcula al usarse, solo al entrenar. Poner una FNO a corregir el campo exige calcular antes el campo con Biot–Savart dentro del modelo, y eso es híbrido.

### 4.2 Qué forma tiene el error que hay que corregir

![Izquierda: parte de la energía del error contenida en las frecuencias bajas, hasta k. Derecha: ε que quedaría en los fallos si se anulasen todas las frecuencias hasta k. Banda: del percentil 10 al 90.](figures/fase3/d1_spectrum.png)

El error de nuestra red es **suave**: el 65 % está en frecuencias bajas, las mismas que describen la forma del plasma. En las bobinas de referencia es solo un 8 %, y lo que queda es el rizado fino entre bobinas. La red no falla en los detalles:
coloca las bobinas un poco mal en conjunto.

**Ojo con esa lectura.** El benchmark puntúa el máximo, no la energía. Si se quitase por completo el error de las frecuencias hasta 4, ε seguiría un 26 % por encima del objetivo y solo cumpliría el 31 % de los fallos. Hay que llegar hasta 7
para que cumpla el 81 %. Para leer el plasma bastan 8 modos por eje; un corrector de campo necesitaría 8 para el grueso del error y 12 o más para igualar a la referencia.

### 4.3 Ventajas, desventajas y veredicto

| A favor | En contra |
|---|---|
| Comparte pesos en toda la superficie. Con solo 5,808 plasmas, esa ayuda puede servir para generalizar | No añade información: la red ya recibe los 81 números que definen el plasma |
| Recibe ya calculadas cosas no lineales (normal, área) | Eso también se le puede dar a la red actual, sin FNO |
| En un estudio con salida vectorial y pocos datos, 2–3 veces menos error que una red densa | Ese estudio no igualó parámetros, y no usa pérdida física |
| Se exporta bien a ONNX con matrices fijas | Cada entrenamiento costaría ~50 % más (estimado) |

**Usos descartados:** sobre las bobinas (cada curva tiene 15 coeficientes y la capa equivale a una matriz por frecuencia) y a través de una corriente intermedia (cortarla en bobinas pierde precisión).

**Veredicto: se prueban dos versiones.**

- **Pura** (ficha 2 del catálogo): una rama que lee el plasma. Su control es la misma red sin la parte de Fourier; sin él no sabríamos si ayuda la FNO o las entradas nuevas.
- **Con Biot–Savart** (ficha 3): calcula el campo de sus propias bobinas, lee el error y corrige dos veces. Es híbrida y va en una tabla aparte. Sirve para medir cuánto vale ver la física al usar la red.

![La FNO pura: lee el plasma como un mapa.](figures/fase3/c2_fno_pura.png)

## 5. Tu idea 2: módulos especializados, todos activos

### 5.1 La idea
No es un *mixture of experts*: no hay un enrutador que encienda unos expertos y apague otros. Aquí cada parte se ocupa de un requisito y trabajan todas siempre. La pregunta es si eso supera a una red única del mismo tamaño.

### 5.2 Lo que medimos

**A favor: hay conflicto (E3).** Al entrenar, cada requisito empuja los pesos en una dirección. El empuje del campo y el de la geometría se oponen en 19 de 20 batches. El coseno mediano es −0.18 (0 = independientes, −1 = opuestos).
El rival es la distancia al plasma: para bajar el error conviene acercar las bobinas, y el requisito lo impide. Cumple el criterio que habíamos fijado. Es una medida ruidosa: en cada batch solo unas 3 filas de 96 incumplen esa distancia.

**A favor: alejar las bobinas del plasma cuesta campo (E2).** Mejorar esa distancia un 5 % empeora ε más de un 5 % en uno de cada cuatro casos. Con la separación entre bobinas y con la curvatura casi no pasa nada. Prohibir del todo que la
geometría toque el campo tampoco sirve: solo le deja un 7 % del movimiento útil para separarse del plasma.

**En contra: en muchos fallos la geometría no estorba.** Cuando solo falla ε, en el 80 % de los casos los otros tres requisitos se cumplen con holgura y ya no empujan. Contando todos los fallos de campo, es el 56 %; en los aciertos, el 96 %.

**Corregir por turnos (E5).** Tomé 24 fallos y los corregí con optimizadores ideales, no con redes:

![Strict y S media por ronda. «Conjunto» corrige todo a la vez; los otros dos alternan campo y geometría.](figures/fase3/d4_correctors.png)

| Corrector | Strict | S media |
|---|---|---|
| Predicción inicial | 0 % | 0.48 |
| Conjunto (control) | 58 % | 0.98 |
| Por turnos, la geometría respeta el campo | 25 % | 0.91 |
| Por turnos, la geometría es libre | 21 % | 0.45 |

Si la geometría ignora el campo, cada turno deshace el anterior y la nota acaba peor que al empezar. Si lo respeta, sube a 0.91: tu intuición de repartir con prioridades se sostiene. Pero **no cumple el criterio en strict**: pedía 10 puntos sobre el libre y el
80 % del conjunto, y la ventaja es de un solo caso de 24. Corregir todo a la vez es mejor. Por eso el módulo geométrico de §5.4 también puede mejorar el campo, no solo evitar tocarlo.

### 5.3 Lo que dice la literatura
- En el trabajo más parecido (redes para ecuaciones físicas, un módulo por pérdida), los módulos son lo mejor en dos problemas de cinco. Con el tamaño igualado, en los dos problemas en que se comprobó, no superan a una red más ancha.
- En visión, traducción y robótica, una red única con una suma de pérdidas bien elegida iguala a los métodos que corrigen los choques.
- **Sumar cuatro cabezas no funciona como especialización.** Si cada una añade un cambio a las mismas bobinas, nada obliga a que «la de curvatura» arregle la curvatura. Con cabezas lineales, sumarlas es igual que tener una.

### 5.4 El diseño que sí tiene sentido

![Módulos en cadena; lo discontinuo son pérdidas que solo existen al entrenar.](figures/fase3/c4_modulos.png)

Es una **cadena con prioridades**: primero el campo y después la geometría. Cada módulo tiene su propia pérdida y no puede tocar el trabajo del anterior. El geométrico paga una penalización **solo si empeora el campo**. Uno solo se ocupa de las tres
métricas geométricas, porque entre ellas casi no chocan (cosenos entre −0.08 y 0).

**Un límite de fondo.** Sin física dentro del modelo, el segundo módulo no ve el error real de su caso: solo puede corregir el error típico. Para verlo haría falta Biot–Savart en inferencia. Esa versión es la más potente y es híbrida.

**Veredicto: se prueba en igualdad con la FNO** (ficha 4). Debe superar a la red única y, si llega a la final, al mismo esquema sin pérdidas por módulo. **Lo que se gana en cualquier caso es
interpretabilidad**: qué cambia cada módulo y qué requisito cae al apagarlo. Para un portfolio tiene valor aunque la nota empate.

Mi primera versión de esta sección era más dura con la idea y le ponía una puerta previa. El revisor en frío mostró que no era justo: había cumplido el criterio fijado, y yo había resumido mal el trabajo más parecido.

## 6. ¿Y si hay varias soluciones válidas?

Era nuestra primera apuesta (A5). Esto es lo que medimos:

| Medida (objetivos sanos) | Strict |
|---|---|
| Una seed, media de las 6 | 30.4 % |
| La mejor de 6, elegida por un oráculo | 35.8 % |
| Las 6 aciertan / no acierta ninguna | 24.9 % / 64.2 % |

Promediar las bobinas de varias redes tampoco es la palanca (900 instancias). Con las tres de la receta actual, S sube 0.026, pero strict solo +0.9 puntos, entre −1.0 y 2.4: no demostrado. Con las seis, de dos versiones distintas, strict **baja** 3.6 puntos.

El oráculo gana 5.4 puntos [4.5, 6.5] y la puerta estaba en 10. Además, en la práctica haría falta una red que eligiera sin calcular física y con un error de alrededor del 5 %.

**No está refutada.** Seis entrenamientos de la misma receta se parecen mucho; un modelo hecho para dar respuestas distintas podría ir mejor. Y tener varias soluciones puede ser parte del problema de
generalización: si la mejor familia de bobinas cambia de golpe entre dos plasmas parecidos, es difícil aprender una regla.

**Por eso entran tres redes de esta familia en la comparación** (fichas 6, 7 y 8 del catálogo): cuatro respuestas con selector, *flow matching* (la variante moderna de la difusión) y un generador de un paso con pérdida física. Mi reserva es con la segunda:
aprende imitando las bobinas de referencia, que están justo en el límite de los cuatro requisitos, así que imitarlas es apuntar al borde.

## 7. Técnicas que no habíamos considerado

| | Idea | Por qué puede ayudar | Duda principal |
|---|---|---|---|
| N1 | Unificar el sentido de θ | Corrige un defecto medido | Puede que ese grupo sea difícil de por sí |
| N2 | Plasmas reales sin bobinas (aparcada) | Ataca la brecha directamente | Requisitos inventados; se parecen a los que ya hay |
| N3 | Elegir qué plasmas entrenar según el progreso | No gasta pasos en lo ya resuelto | Puede llenarse de casos imposibles |
| N4 | Regularización | La receta no tiene ninguna explícita | En regresión precisa puede estorbar |
| N5 | Optimizador que precondiciona cada matriz (SOAP, Muon) | Mejora en problemas físicos publicados | En redes sencillas a veces empata |
| N6 | Red más profunda, o entrenar más pasos | Barato de probar | Sin datos nuevos, la profundidad no ayudó en el propio artículo |
| N7 | Dar a la red la normal y el área del plasma | Barata; es el control de la FNO | La red puede calcularlas sola |
| N8 | Separar campo y geometría en la pérdida | Hoy, si falla la geometría, se frena el campo | Efecto quizá pequeño |
| N9 | Módulos en cadena con penalización | §5.4 | §5.4 |

N1 se aplica a todas las redes. N7 es el control de la FNO y N9 es la ficha 4. N4, N5 y N8 se probarán después, sobre la red ganadora.

**Descartadas con motivo:** castigar el máximo con potencias muy altas (en un estudio, la potencia 8 da 54 % de error; la 2, 3.5 %, y la 4, 2.4 %), usar las simetrías del problema para multiplicar los datos (son exactas, pero las copias no se parecen a ningún plasma del dataset),
doble precisión y aprendizaje por refuerzo.

**De la física clásica (L1)** queda una idea útil: ninguno de los códigos de bobinas que leímos optimiza el máximo del error; todos optimizan una media. El benchmark puntúa el máximo. Y un trabajo de hace seis días (XCoil), con 200,000 diseños de
entrenamiento, obtiene un error 3.4 veces el de su optimizador aun con 8 pasos de refinado. El problema es difícil para todos.

## 8. Qué cambia en el plan

### 8.1 La propuesta D-035, retirada
Proponía empezar por los datos: medir si las mezclas tenían solución y añadir plasmas de fuera. No la aprobaste, por dos razones que ahora son normas del proyecto:

- **Lo primero es que la física sea correcta.** Ningún dato inventado entra en un entrenamiento sin comprobarlo antes.
- **La prioridad son los datos oficiales de Proxima.**

### 8.2 La Fase 5: comparar arquitecturas (D-036, D-038, D-039)
Mismas reglas para todas: ejemplos oficiales físicamente correctos de `variable_shape`, θ unificado, mismo tamaño (~7.3 millones de pesos), mismos pasos y misma pérdida física, salvo la difusión, que aprende imitando.

| Red (ficha del catálogo v2) | Papel |
|---|---|
| ResMLP con máscara (1) | Control: 3 seeds con `variable_shape` y 3 solo con `fixed_shape` |
| ResMLP más profunda y por bobina (1) | Se comparan |
| **FNO pura** (2) | Se compara, con su control sin ondas |
| **Módulos especializados** (4) | Se compara |
| Transformer por bobina (5) | Se compara |
| Varias respuestas y selector (6) | Se compara |
| Difusión / *flow matching* (7) | Se compara |
| Generador de un paso con física (8) | Se compara |
| **FNO con Biot–Savart** (3) | Tabla aparte, con su control sin FNO |

| Etapa | Qué | Unidades de ~75 min de T4 |
|---|---|---|
| 0 | Filtro de datos, θ, batches por máquina, pruebas de cada red y tiempos | 3–4 |
| 1 | El control de dos maneras: ¿ayudan los otros tipos de máquina, a igual cómputo? | 6.5–7 |
| 2 | Dos velocidades de aprendizaje por red | 4–5 |
| 3 | Primera ronda, 1 seed por red | 20–27 |
| 4 | Las tres mejores puras, con 3 seeds nuevas | 11–18 |
| 5 | Confirmación: un único uso de `test` y DESC | – |

Suman 55–76 horas de T4 (estimadas), entre dos y dos semanas y media de la cuota gratuita de Kaggle. Gana la que supere al control en 3 puntos de strict con 3 seeds. Con una sola seed solo se descarta.

### 8.3 Qué cambia en las apuestas

| Apuesta | Ahora |
|---|---|
| A3 Canonicalizar | Las bobinas no; la entrada (θ), sí |
| A4 Datos por física | Aparcada en lo que añade plasmas |
| A5 Varias soluciones | Entra en la comparación con tres redes |
| A6 Sesgo físico en la salida | Baja |
| A8 Refinamiento dentro del modelo | Una versión corta: la FNO con Biot–Savart |
| FNO y módulos | Nuevas, con las mismas reglas que las demás |

## 9. Control de calidad

Un subagente sin contexto previo abrió los papers originales, recalculó nuestras cifras con su propio código y buscó conclusiones sin prueba.

**Lo que confirmó:** todas las cifras de E1, E2, E3, E4 (mejor de 6) y E6; el 35 % de θ; el recuento de plasmas sin usar; y las cifras que revisó en 17 papers. La comparación de E6 es limpia: misma malla, mismos estratos y requisitos parecidos.

**Lo que obligó a corregir:**

| Problema | Corrección |
|---|---|
| E6 se usaba para concluir que faltan plasmas | Se explica qué no separa, y se añadió una medida con plasmas inventados (§3.1) |
| La idea de los módulos se trataba con más dureza que la FNO | Mismas reglas para las dos |
| Dos papers resumidos a medias, uno en contra de los módulos | Corregidos en la ficha y aquí |
| «El conflicto local es nulo» se apoyaba en una mediana que escondía casos malos | Se da la proporción de casos que empeoran |
| El error «de baja frecuencia» ocultaba que el máximo no baja igual | Añadido en §4.2 |
| Curva de datos con la mitad de los plasmas: efecto en el límite de lo detectable | Con un cuarto |
| Aplazar las varias soluciones como si estuvieran refutadas | Ahora se dice que no lo están, y entran en la comparación |

**Segunda revisión independiente (2026-12-22).** A petición tuya, otro agente Opus revisó con esfuerzo alto el catálogo v2, el documento de datos y el plan de la Fase 5. No encontró nada crítico. Comprobó todas las cifras de datos, demostró a mano
la corrección de θ y verificó que 18 de las 19 redes no dejan pasar nada de las ranuras vacías. Encontró seis fallos importantes, ya corregidos:

| Problema | Corrección |
|---|---|
| El flujo normalizante (ficha 14) dejaba pasar ruido de las ranuras vacías a las bobinas reales | Ruido, escala y desplazamiento a cero en las ranuras vacías; test nuevo en las 19 redes |
| El coste de la ficha 6 ignoraba que calcula la física de cuatro propuestas | 4–5 unidades; total 55–76 h de T4 |
| La seed con la que se elige una finalista contaba en la comparación final | La final usa 3 seeds nuevas |
| El control de dos maneras no medía exactamente lo que decía | Se presenta como aportación a igual cómputo; el de `fixed_shape` solo se evalúa en su celda |
| La búsqueda de plasmas con punta usaba pocos cortes | 97 cortes y una segunda prueba: 70 plasmas en vez de 39 |
| Algunas bobinas de referencia no rodean el plasma | Cuarta comprobación; quitarlas o no es decisión tuya |

Corregí también 16 detalles menores: cifras redondeadas, textos desfasados y riesgos del ONNX con máquinas variables.

**Errores propios corregidos por el camino:**

- El primer corrector de E5 daba pasos demasiado grandes y medía en una malla gruesa. Lo detecté en la prueba con 4 casos y se corrigió antes de la ejecución real.
- E3 ocupaba 4 GB y dejó el portátil sin memoria. Se reescribió por filas y bajó a 2.6 GB.
- Una ficha de L1 suponía que nuestra red escala la salida como los baselines. No es así, y se retiró el experimento que se apoyaba en ello.
- Nuestra documentación decía que la receta usa AdamW. En la práctica no hay decaimiento de pesos, igual que en el código original.

## 10. Limitaciones

- **Nada de esto se ha entrenado.** Los efectos esperados son hipótesis; para eso está la Fase 5.
- **Los diagnósticos usan una seed** (salvo E4 y la comparación por distancia y por θ, que usan seis) y muestras de entre 24 y 600 casos.
- **E3 mide el final del entrenamiento**, en pocos ejemplos activos por batch: los gradientes son ruidosos.
- **La evidencia de los papers es de otros dominios**: imágenes, ecuaciones en derivadas parciales, redes eléctricas o datos tabulares.
- **Lectura parcial** en varias fichas, y cada una lo indica. No se pudo leer NESCOIL (1987) ni Stellaris, que son de pago.
- **El catálogo v2, el documento de datos y el plan pasaron una revisión independiente el 2026-12-22.** Encontró seis fallos importantes, ya corregidos (§9), y ninguno crítico.
- **Los diagnósticos se hicieron en `fixed_shape`.** La Fase 5 usará `variable_shape`; con número de bobinas variable las conclusiones pueden cambiar.

## 11. Qué te toca a ti

Nada de esto bloquea la Fase 5. Guía completa en `docs/literature/L1_bobinas/_sintesis.md` §6.

| Paper | Qué leer | Qué debes sacar |
|---|---|---|
| **REGCOIL** (Landreman 2017) | §I, §II con la Fig. 1, Ec. 8, §V con la Fig. 7 | Por qué el problema está mal planteado y cómo lo arregla regularizar |
| **FOCUS** (Zhu 2018) | §2.2, §3.2–3.3, §5.1 | Misma parametrización que la nuestra; lento hasta con derivadas exactas |
| **Wechsung 2022** | Las 3 páginas | Bobinas más largas, menos error; 8 arranques y se elige el mejor |
| **Kappel–Landreman 2023** | §II, §IV con la Fig. 7 | Qué hace difícil a un plasma |
| **Amos** (tutorial) | §2.2 y §5 | El nombre de lo que hacemos y sus límites conocidos |

Pendiente además: tu test de Feynman.

## 12. Cómo reproducir

```bash
uv run python scripts/fase3/check_references.py                    # comprueba las citas (red)
uv run python scripts/fase3/diagnostics.py e6 e1a e1b e2 e3        # ~1 h en el PC Ryzen
uv run python scripts/fase3/diagnostics.py e5 --n 24               # ~1 h
uv run python scripts/fase3/diagnostics.py e4 --n 900              # ~1.3 h
uv run python scripts/fase3/diagnostics.py e7                      # ~15 min
uv run python scripts/fase3/diagnostics.py summary                 # cifras y figuras
uv run python scripts/fase3/architecture_diagrams.py               # catálogo: tamaños y diagramas
uv run python scripts/fase3/official_data_audit.py --n 200         # física de los datos oficiales
uv run python scripts/fase1/build_report_pdf.py docs/reports/03_fase3_informe.md
```

Los diagnósticos necesitan los checkpoints de la Fase 2, que solo están en local. Las cifras quedan en `docs/reports/figures/fase3/numbers_diagnostics.json`.

## 13. Glosario

- **Batch:** grupo de ejemplos que la red usa en cada paso de entrenamiento.
- **Brecha de generalización:** diferencia de acierto entre los datos de entrenamiento y datos nuevos.
- **Control:** versión igual en todo salvo en lo que se quiere probar.
- **Criba:** prueba barata con una sola seed; solo sirve para abandonar una idea.
- **ε (error de campo):** máximo de |B·n|/|B| sobre la frontera del plasma.
- **F-FNO:** variante de la FNO que trata cada eje por separado y usa menos parámetros.
- **FNO (Fourier Neural Operator):** red que aprende pesos por frecuencia sobre una función periódica.
- **Gradiente:** dirección en la que hay que cambiar los pesos para bajar una pérdida.
- **Híbrido / puro:** con o sin física, optimización o datos dentro del modelo al usarlo.
- **LM (Levenberg–Marquardt):** optimizador de segundo orden, muy eficaz cerca de una solución.
- **Modo, frecuencia:** cada onda de la serie de Fourier; modos bajos = variaciones suaves.
- **Objetivo sano:** el que no viene de una optimización de referencia fallida.
- **Oráculo:** elección perfecta, imposible en la práctica; mide el máximo alcanzable.
- **PCGrad:** método que quita a cada gradiente la parte que se opone a los demás.
- **Seed:** semilla aleatoria de un entrenamiento. **Strict:** cumple los cuatro requisitos con tolerancia 10⁻³.
- **θ:** ángulo que recorre la sección del plasma.
