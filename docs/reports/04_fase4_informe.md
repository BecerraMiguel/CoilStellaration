---
title: "Fase 4 — Mallas, márgenes y protección de la pérdida física"
subtitle: "Proyecto coilgen · benchmark CoilStellaration"
author: "Claude (Opus 5.6, sesión principal) para Miguel Becerra"
date: "2026-12-23"
---

# Fase 4 — Mallas, márgenes y protección de la pérdida física

**Proyecto `coilgen` · benchmark CoilStellaration (Proxima Fusion, arXiv:2611.12689)**
Informe para Miguel Becerra · 2026-12-23 · Claude (Opus 5.6), sesión principal.
Fuente versionada de este PDF: `docs/reports/04_fase4_informe.md`. Criterios, escritos antes de medir: `docs/reports/04_criterios.md`.

## Resumen ejecutivo

La red entrena con una versión barata de la física y la examinan con otra más fina. Esta fase ha medido cuánto se pierde por el camino y ha dejado lista la pérdida que usarán todas las redes de la Fase 5: `configs/fase5/loss.yaml`.

1. **La pérdida de la Fase 2 tenía un punto ciego en la distancia entre bobinas.** De 16 predicciones que la incumplen, veía 11 como correctas. La causa: todas las bobinas movían sus puntos a la vez. Ahora cada una lleva su propio desplazamiento y no se escapa ninguna, sin coste apreciable.
2. **El campo necesita 80 puntos por bobina, no 64.** Cuando una bobina pasa cerca del plasma, 64 puntos inventan picos de campo de hasta un 50 %. Con 80, el peor caso baja al 8 %. Cada paso tarda entre un 13 y un 17 % más.
3. **Tus márgenes se confirman:** 4 % entre bobinas, 3 % al plasma, 3 % en curvatura y 15 % en campo. Los de geometría tienen ahora un motivo medido.
4. **Las bobinas colapsadas quedan vigiladas y penalizadas** desde el primer paso. La protección no toca ninguna de las 132,024 referencias válidas.
5. **El campo pesaba el doble en las máquinas de 8 bobinas que en las de 4,** sin que nadie lo hubiera decidido. Corregido.
6. **El criterio de velocidad nuevo se cumple:** validar `fixed_shape` entero tarda 5.8 minutos en una T4, con un límite de 10.
7. **La pérdida nueva no daña a la red, pero tampoco la mejora en un entrenamiento corto.** Con 3 seeds, S cambia +0.001 [−0.005, +0.007]. Si ayuda, se verá en los entrenamientos completos de la Fase 5.
8. **No esperes un salto en strict.** Solo el 1.5 % de los casos falla únicamente por geometría. Lo que falla es el campo, y eso depende de la red. Esta fase quita errores de medida, no el problema de fondo.

| Criterio fijado antes de medir | Límite | Resultado | |
|---|---|---|---|
| C0. El «valor real» es fiable | < 0.05 % | < 0.0001 % | Cumple |
| C1. Error que queda: d_CC / d_CP / curvatura / campo | 2 / 1 / 1 / 5 % | 1.7 / 0.9 / 0.1 / 4.1 % | Cumple |
| C2. Error de un paso, menor que el margen | 4 / 3 / 3 / 15 % | 1.1 / 1.5 / 0.8 / 6.3 % | Cumple |
| C3. La malla de checkpoint decide como la oficial | ≥ 99 % | 99.3–99.5 % | Cumple |
| C4. Coste extra por paso | ≤ 25 % | 13–17 % | Cumple |
| C5. La protección no toca referencias válidas | 0 | 0 de 132,024 | Cumple |
| C6. La pérdida nueva no empeora la red | ΔS > −0.03 | +0.001 [−0.005, +0.007] | Cumple |
| C7. Validación completa en una T4 | < 10 min | 5.8 min | Cumple |

## 1. En qué consistía la fase

La red aprende siguiendo gradientes. Para entrenarla contra la física, y no solo por parecido con unas bobinas de ejemplo, las cuatro métricas del benchmark tienen que estar programadas de forma que JAX pueda derivarlas. Eso es `coilgen.physics`.

**El núcleo ya estaba hecho.** Se adelantó a la Fase 2 (D-028), porque hacía falta para reproducir la receta pública:

| Ya hecho en la Fase 2 | Resultado |
|---|---|
| Las cuatro métricas en JAX, con sus gradientes | Comprobados contra diferencias finitas |
| Paridad con DESC, el programa oficial | Error máximo de 2.2 × 10⁻⁵ en geometría y 1.5 × 10⁻¹¹ en campo; 100 % de acuerdo en strict |
| Distancia al plasma con signo (D-027) | Negativa si la bobina entra en el plasma |
| Origen aleatorio de los puntos (D-026) | Explicado en §2.4 |

**Lo que faltaba** era saber si la versión barata de esa física, la que se usa al entrenar, es fiable: convergencia en resolución, márgenes, protección contra bobinas colapsadas y varios remates. Se cierra **antes** de entrenar el control de la Fase 5 porque todas las redes compartirán la misma pérdida. Cambiarla después obligaría a repetir entrenamientos.

**Lo que decidiste al aprobar el plan:**

| Tema | Decisión |
|---|---|
| Criterio «100 veces más rápido que DESC» | Se cambia por: validar las 2,755 filas de `fixed_shape` en menos de 10 minutos en una T4, sin perder la paridad (§7) |
| Entrenamiento corto en GPU | Sí: pérdida vieja contra nueva, 3 seeds cada una (§8) |
| Tus derivaciones a mano (campo de un filamento, curvatura) | Aplazadas. No están en este informe |

## 2. Los conceptos, explicados

Esta sección recoge lo que hablamos antes de empezar. Todo sale de un mismo hecho: **la red entrena con una versión barata y gruesa de la física, y la examinan con otra más fina.**

### 2.1 ¿Mallas de qué?

Son **listas de puntos donde medimos**. En elementos o diferencias finitas, la malla sirve para resolver una ecuación: en cada celda hay una incógnita. Aquí no hay incógnitas. La bobina y el plasma son fórmulas exactas (series de Fourier), y la malla solo dice en qué puntos las miramos. Lo que sí se conserva es la idea que ya conoces: se refina hasta que el resultado deja de cambiar.

Hay dos sitios donde se ponen puntos:

- **A lo largo del filamento.** Sirven para sumar Biot–Savart y para buscar la curvatura máxima y las distancias mínimas.
- **Sobre la superficie del plasma.** Es una cuadrícula en θ (vuelta corta) y φ (vuelta larga), para el error de campo y la distancia bobina–plasma.

![Una referencia del dataset (3 periodos, 5 bobinas). Izquierda: los puntos con los que entrena la receta. Derecha: el error de campo sobre medio periodo de plasma y los 32 × 16 puntos donde se mira. El círculo marca el máximo real, que cae entre puntos.](figures/fase4/f1_puntos.png)

### 2.2 Paso, caso, batch, checkpoint y evaluador

- **Caso.** Una fila del dataset: un plasma, sus cuatro requisitos y sus bobinas de referencia. Hay 125,125 para entrenar.
- **Batch o lote.** Los casos que se procesan juntos: 96. Con uno solo, la corrección dependería de un plasma particular y sería muy ruidosa. Con los 125,125, cada paso sería lentísimo.
- **Paso.** Una corrección de la red. Se eligen 96 filas al azar, la red propone bobinas, se calcula la pérdida de cada una, se hace la media y se ajustan los pesos **una vez**. Son 100,000 pasos, así que cada fila pasa unas 77 veces.
- **Checkpoint.** Una copia guardada de la red. Cada 2,000 pasos se examina con 512 casos de validación y se conserva la mejor, que no siempre es la última.
- **Evaluador.** El programa oficial de Proxima, hecho con DESC, que pone la nota. Su malla no la elegimos nosotros.

### 2.3 Las tres mallas

Cada momento usa la suya. Con 3 periodos y 5 bobinas:

| Qué se mide | Entrenar (receta) | Elegir checkpoint | Evaluador |
|---|---|---|---|
| Puntos por bobina | 64 (128 en curvatura) | 161 | 401 |
| Error de campo: puntos del plasma | 32 × 16 = 512 | 33 × 65 = 2,145 | 81 × 161 = 13,041 |
| Distancia al plasma: puntos del plasma | 32 × 96 = 3,072 | 65 × 99 = 6,435 | 161 × 483 = 77,763 |

**¿Por qué 128 en curvatura?** Depende de la segunda derivada, así que tiene picos estrechos y necesita más puntos. Además es barata: cada punto se calcula solo, mientras que el campo y las distancias comparan todos con todos.

### 2.4 El origen aleatorio (D-026)

Una bobina es una curva r(t), con t de 0 a 2π. El **origen** es dónde cae el primer punto. Moverlo no cambia la bobina, pero sí los puntos que se miran.

**El problema.** Muestrear nunca exagera un defecto: la curvatura máxima medida es menor o igual que la real, y la distancia mínima medida, mayor o igual. Con los puntos siempre fijos, la red puede aprender a esconder un pico entre dos de ellos. Es como un radar fijo: frenas donde está, no en toda la carretera.

**La solución.** En cada paso, todos los puntos se desplazan juntos una fracción al azar del hueco entre ellos. En un paso suelto el pico puede escaparse, pero a lo largo del entrenamiento se vigila la curva entera.

![La curvatura de una bobina de referencia cerca de su pico, con 64 puntos. El ejemplo está elegido para que se vea bien. Izquierda: con puntos fijos, el pico se ve un 17 % más bajo de lo que es, siempre. Derecha: con seis desplazamientos al azar, algún paso lo encuentra.](figures/fase4/f2_pico.png)

De aquí salen los dos errores que mide el estudio:

- **Error de un paso:** lo que se escapa con un desplazamiento suelto. Se corrige en los pasos siguientes.
- **Error que queda:** lo que no se ve ni juntando 20 desplazamientos. Es el peligroso, porque la red no lo descubre nunca.

### 2.5 Por qué no todo converge igual

- **Biot–Savart es una integral** de una función periódica y suave. Con puntos equiespaciados, el error baja de forma exponencial: a partir de cierto número de puntos, desaparece de golpe.
- **La curvatura máxima, las distancias mínimas y el error de campo máximo son extremos.** Dependen de lo cerca que caiga un punto del peor sitio. El error baja con el cuadrado del hueco: el doble de puntos, unas 4 veces menos error.

## 3. El test de convergencia

### 3.1 Cómo se hizo

1. **Criterios antes que datos.** Quedaron escritos y con commit antes de medir (`04_criterios.md`). No fueron una predicción a ciegas: al preparar el plan ya había mirado 25 referencias de entrenamiento y visto indicios del problema de d_CC. El estudio usa otras filas.
2. **Muestra: 304 diseños.** 12 referencias de cada una de las 17 combinaciones de periodos y bobinas, todas de nuestra validación y físicamente correctas, más 100 predicciones de nuestra receta. Las predicciones importan porque la red puede cometer errores que las referencias no tienen. `test` no se usó.
3. **Valor real.** Cada diseño se mide con una malla fina y después se hace zoom alrededor de los peores puntos. Al duplicar los puntos de partida cambia menos de un 0.0001 % (percentil 95); el criterio pedía menos de un 0.05 %.
4. **Un mando cada vez.** Se refina una sola cosa, con todo lo demás fino.
5. **Veinte desplazamientos al azar** con la malla exacta de entrenamiento, para separar el error de un paso del error que queda.

El error se da en % del valor real. Se mira el **percentil 95**: 95 de cada 100 diseños tienen un error menor.

### 3.2 Cuánto error tiene cada malla

![Error frente al número de puntos. La línea discontinua es lo que usa la receta. Las dos escalas son logarítmicas: una recta es una convergencia por potencias, y una caída en picado, exponencial.](figures/fase4/f3_convergencia.png)

- **Biot–Savart cae en picado,** como se esperaba: un 97 % de error con 32 puntos, 3.6 % con 48, 0.6 % con 64 y 0.02 % con 96.
- **La curvatura no preocupa.** En un paso se escapa un 5.5 % (percentil 95), pero con 20 desplazamientos queda un 0.1 %.
- **El error de campo es lo que peor se ve en un paso suelto:** se queda corto un 6 % de mediana. Con 20 desplazamientos, la mediana baja al 0.5 %.
- **La distancia entre bobinas no se arregla con los pasos.** Es el problema que explica el apartado siguiente.

### 3.3 El punto ciego de d_CC

La receta mueve los puntos de todas las bobinas **con el mismo desplazamiento**. Si el punto más cercano entre dos bobinas cae entre dos puntos de una y sobre un punto de la otra, al mover las dos a la vez siguen igual de desfasadas. Ese acercamiento no se ve nunca, por muchos pasos que se den.

| d_CC, 64 puntos por bobina | Tras 10 pasos | Tras 20 | Tras 80 | Tras 320 |
|---|---|---|---|---|
| Un desplazamiento para las dos (receta) | 14.0 % | 14.0 % | 14.0 % | **14.0 %** |
| Uno para cada una (nueva) | 3.3 % | 1.5 % | 0.5 % | **0.1 %** |

**No es un detalle teórico.** De las 100 predicciones de nuestra receta, 16 incumplen d_CC de verdad. Su propia pérdida veía **11 de ellas como correctas**, y a 9 no les aplicaba ninguna penalización, ni con el margen del 4 %. La red no podía corregirlas. Con desplazamientos propios, no se escapa ninguna de las 16.

Además, en las predicciones el error es unas tres veces mayor que en las referencias (23 frente a 8 %). Encaja con que la red haya aprendido a apoyarse en ese hueco, aunque no lo demuestra.

![Lo que sigue sin verse tras 320 pasos, máquina a máquina. Con la receta, el error pasa del margen en 11 de las 17; con el arreglo, solo en una, por un único diseño.](figures/fase4/f4_maquinas.png)

El arreglo no añade ni un punto, y el tiempo por paso no cambia de forma apreciable (entre un 1 y un 3 %).

**Queda un caso rebelde.** Es una referencia con dos bobinas a 0.065 radios menores. Tras 320 pasos la malla todavía las ve un 17 % más separadas. Es el mismo diseño en el que se equivoca el evaluador oficial (§3.7).

### 3.4 El error de campo: 80 puntos en lugar de 64

Sumar Biot–Savart con 64 puntos por bobina basta casi siempre, pero no cuando una bobina pasa cerca del plasma. En esos casos la suma **inventa** picos de campo que no existen: hasta un 50 % en el peor diseño. Entrenando, eso empuja a la red a corregir un problema falso.

| Puntos por bobina en Biot–Savart | Error que queda (percentil 95), todos | Solo referencias | Peor diseño | Coste extra por paso |
|---|---|---|---|---|
| 64 (receta) | 4.7 % | 5.6 % | 50 % | — |
| **80 (nueva)** | **4.1 %** | **4.7 %** | **8 %** | **13–17 %** |
| 96 | 3.9 % | 4.4 % | 8 % | 25–29 % |

Con 64 puntos el criterio (5 %) se cumple en el conjunto, pero solo gracias a las 100 predicciones, que son todas de 3 periodos y 5 bobinas. En las referencias, que cubren las 17 máquinas de la Fase 5, no se cumple. Por eso lo subí.

El error que sigue quedando viene de los puntos del plasma, no de los de la bobina. Está cubierto por el margen del 15 %.

### 3.5 Las mallas elegidas

| Malla de entrenamiento | Receta | Fase 5 | Motivo |
|---|---|---|---|
| Biot–Savart, puntos por bobina | 64 | **80** | Picos falsos cerca del plasma |
| d_CC, puntos por bobina | 64 | 64, **con desplazamiento propio** | Punto ciego. Cumple: 1.7 % con un límite del 2 % |
| d_CP, puntos por bobina | 64 | 64 | Cumple: 0.9 % con un límite del 1 % |
| Curvatura, puntos por bobina | 128 | 128 | Cumple de sobra: 0.1 % |
| Puntos del plasma | 32 × 3.2 por bobina (campo), 32 × 16 por medio periodo (d_CP) | Iguales | Cumplen |

**El peso ya no depende de la malla.** La penalización **suma** sobre los puntos, no promedia, así que más puntos significaban más peso. Había un efecto escondido: el número de puntos de plasma crece con el de bobinas, y el campo pesaba el doble en una máquina de 8 bobinas que en una de 4 (832 puntos frente a 416). La pérdida nueva lo corrige. Con 3 periodos y 5 bobinas el factor es 1, así que ahí nada cambia.

### 3.6 La malla que elige el checkpoint

Se compararon las decisiones de la malla intermedia con las oficiales, en las 2,755 filas de validación de `fixed_shape` y las tres seeds de la receta. **Coinciden en el 99.3, 99.5 y 99.4 % de los casos,** por encima del 99 % que pedía el criterio, así que se queda como está.

Cuando falla, siempre falla en el mismo sentido: aprueba de más, entre 0.5 y 0.7 puntos de strict. Por eso las cifras que se publican salen siempre de la malla oficial.

### 3.7 La malla oficial tampoco es perfecta

Frente al valor real, el evaluador se queda corto un 0.4 % de mediana en el error de campo (percentil 95: 2 %) y un 0.1 % en curvatura (0.9 %). En d_CC, el percentil 95 es del 1.1 %, y en un caso mide **el doble** de la distancia que hay entre dos bobinas (0.132 frente a 0.065 radios menores).

No cambia nada para nosotros: los requisitos salieron de esa misma malla, y la nota también. Pero conviene saberlo si algún día se habla de construir esas bobinas.

## 4. Márgenes

### 4.1 Qué son y por qué hacen falta

Los requisitos de cada caso son justo lo que logró su bobina de referencia. Por eso la referencia está en el borde de los cuatro límites, y con 0.05 mm de error la mitad de los casos ya pierde strict. La penalización tiene que empezar **antes** de incumplir, para que la red apunte hacia dentro.

**A la red no le decimos nada del margen.** Recibe el objetivo real, y el margen está en la pérdida, la función que la corrige. Para la distancia entre bobinas:

```
penalización = max(0, 1.04 − distancia / objetivo)²
```

| Distancia lograda / pedida | ¿Cumple? | Penalización | Efecto |
|---|---|---|---|
| 0.98 | No | 0.06² = 0.0036 | Empuja a separar |
| 1.02 | Sí | 0.02² = 0.0004 | Sigue empujando, más flojo |
| 1.05 | Sí | 0 | La deja en paz |

La fila del medio es el margen en acción. En curvatura y campo es al revés, porque hay que quedar por debajo: con 0.97 se penaliza desde el 97 % del máximo permitido.

![La penalización y su margen. Izquierda: los tres casos de la tabla. Derecha: el cambio de la curvatura.](figures/fase4/f5_margen.png)

### 4.2 De la penalización a los pesos

1. Se suman las penalizaciones: `log(1 + campo + 300 · geometría + 0.02 · parecido a la referencia)`.
2. JAX calcula cómo cambia ese número con cada peso de la red: el gradiente.
3. Cada peso se mueve un poco en la dirección que lo baja.

Tras 100,000 pasos, la red ha aprendido a apuntar hacia dentro. **Al usarla ya no hay penalización ni margen**, y la nota se calcula con el objetivo real.

### 4.3 De dónde salen los valores

La regla que acordamos para la geometría es **margen = error de la malla + 2 %**. El 2 % cubre la imprecisión de la propia red (Fase 1: con 1.5 mm de error, los requisitos se mueven entre un 1 y un 2 %). El error de la malla lo da ahora el test:

| Requisito | Error de malla que queda | Redondeado a 0.5 | + 2 % | Margen de la Fase 5 | Antes |
|---|---|---|---|---|---|
| d_CC | 1.66 % | 2.0 % | 4.0 % | **4 %** | 4 % |
| d_CP | 0.90 % | 1.0 % | 3.0 % | **3 %** | 3 % |
| Curvatura | 0.09 % | 0.5 % | 2.5 % | **3 %** (mínimo acordado) | 1.5 % |
| Campo | — | — | — | **15 %** | 15 % |

Los valores que te gustaron se confirman. Los dos primeros venían de la receta pública, y ahora tienen un motivo medido. El del campo no sale de esta regla, porque la imprecisión de la red en el campo es mucho mayor que un 2 %.

**Más margen no siempre es mejor.** Alejar las bobinas del plasma un 5 % empeora el campo más de un 5 % en uno de cada cuatro casos. Por eso no se sube ninguno «por si acaso».

### 4.4 Qué se puede esperar

Poco en strict. Estos son los fallos de nuestra receta en validación (3 seeds, objetivos sanos):

| Requisito | Casos que fallan | Cuánto se pasan (mediana) |
|---|---|---|
| d_CC | 16.5 % | 8 % |
| d_CP | 5.0 % | 2 % |
| Curvatura | 3.8 % | 11 % |
| Campo | 67 % | 84 % |

Solo el **1.5 %** de los casos falla únicamente por geometría. Ese es el techo de lo que pueden dar en strict los márgenes y el arreglo de d_CC. En S puede notarse algo más, porque cada requisito cuenta por separado.

El margen del campo sí merece una prueba más adelante, con la red ganadora: un 3.3 % de los casos falla solo por el campo y por menos de un 10 %.

## 5. Bobinas colapsadas y corrientes nulas

**El agujero.** El error de campo es |B·n|/|B|, un cociente que no depende de la escala de las corrientes. Eso deja tres trampas en la pérdida:

- **Todas las corrientes a cero:** el código da 0/10⁻³⁰ = 0, un campo «perfecto» sin campo.
- **Una bobina reducida a un punto:** da curvatura 0, también «perfecta».
- **Una sola bobina casi apagada:** cuenta para el número de bobinas, pero no trabaja. Es el caso más verosímil.

El evaluador ya da un cero en los dos primeros casos. El riesgo es perder un entrenamiento, no obtener una nota falsa.

**Por qué no había pasado.** La pérdida no empuja las corrientes hacia cero, y al encoger una bobina su curvatura se dispara antes de llegar al punto. Además, el término de parecido la acerca a la referencia.

**La solución son dos piezas que trabajan a la vez, en el mismo entrenamiento:**

- **Vigilar.** En cada checkpoint se apuntan la corriente más débil, la bobina más corta y la fracción de casos con alguna bobina por debajo de los mínimos. No afecta a la red.
- **Penalizar.** Un término más en la geometría, que vale cero mientras las bobinas sean normales. Actúa si una corriente baja de **0.15 veces la media** de sus compañeras o si una bobina mide menos de **0.8 veces 2πa**, el contorno medio del plasma. Una bobina que rodea el plasma no puede ser mucho más corta que ese contorno.

**Comprobado en todas las referencias válidas.** Ninguna activa la penalización:

| | Mínimo exigido | La más débil de 125,143 (train) | La más débil de 6,881 (validación) |
|---|---|---|---|
| Corriente / media de sus compañeras | 0.15 | 0.22 | 0.20 |
| Longitud / 2πa | 0.8 | 0.89 | 1.26 |

Hay un test para cada trampa: una bobina sin corriente y una reducida a un punto dan ahora penalización 1 cada una (multiplicada por 300 en la pérdida), con gradiente finito.

**Cómo se verá en la Fase 5.** Es un solo entrenamiento. Si la protección no se activa nunca, no habrá cambiado nada. Si se activa, saldrá en el registro de cada checkpoint: `least_current`, `least_length` y `weak_coils`.

## 6. Remates

- **Dos espiras coaxiales.** Dos bobinas circulares de distinto tamaño, altura y corriente en el mismo eje, con sus copias por simetría. Nuestro campo coincide con la fórmula exacta con un error relativo menor de 10⁻¹². Confirma que los campos de bobinas distintas se suman bien, cada uno con su posición y su signo.
- **Cobertura.** Los tests ejecutan el **100 %** de las líneas de `coilgen.physics`. Se pedía un 90 %.
- **Tamaño de lote.** Un paso completo de una ResMLP de 7.4 millones de pesos en la T4, con la pérdida nueva:

| Lote | 3 periodos, 5 bobinas | 5 periodos, 7 bobinas | 2 periodos, 8 bobinas |
|---|---|---|---|
| 32 | 18 ms · 0.2 GB | 35 ms · 0.3 GB | 24 ms · 0.3 GB |
| 64 | 29 ms · 0.7 GB | 78 ms · 1.7 GB | 40 ms · 0.9 GB |
| **96** | **41 ms · 1.0 GB** | **106 ms · 2.6 GB** | **59 ms · 1.5 GB** |
| 128 | 56 ms · 1.4 GB | 141 ms · 3.4 GB | 78 ms · 2.0 GB |
| 192 | 76 ms · 2.0 GB | 211 ms · 5.1 GB | 108 ms · 2.1 GB |

La T4 tiene 15 GB. La memoria no limita a una ResMLP ni con 192, y el tiempo por caso apenas mejora a partir de 64. El lote de 96 está bien como está. Las redes más pesadas hay que medirlas aparte: LÁMINA-F, por ejemplo, no cupo con 96.

**Versiones suaves de mínimos y máximos.** Estaban en el plan para que el gradiente no dependiera de un solo punto. Se cierran sin hacer: la pérdida penaliza a la vez **todos** los puntos que incumplen, así que el gradiente ya viene repartido. Si alguna vez hicieran falta, hay una versión en `analysis/diagnostics.py`.

## 7. El criterio de «100 veces más rápido»

**Qué se comparaba.** Nuestro evaluador frente al de DESC, con las mismas bobinas y la misma GPU. Se escribió antes de medir nada, marcado como «a confirmar».

| Segundos por caso | DESC | Nuestro código | Ventaja |
|---|---|---|---|
| T4 | 0.76 | **0.125** | 6 veces |
| Este PC | 8.6 | 2.5 | 3 veces |

**Por qué no llega a 100.** Para el campo hay que combinar cada punto del plasma con cada punto de cada bobina, y con la malla oficial los dos programas hacen casi las mismas cuentas:

| Malla | Plasma × bobinas × copias por simetría | Operaciones |
|---|---|---|
| Oficial | 13,041 × 2,005 × 6 | 157 millones |
| Entrenamiento, Fase 2 | 512 × 320 × 6 | 1.0 millón |
| Entrenamiento, Fase 5 | 512 × 400 × 6 | 1.2 millones |

No hay un factor 100 que ganar sin cambiar la malla. **La velocidad que importa viene de ahí:** entrenar usa unas 130 veces menos operaciones que evaluar. Los 100,000 pasos tardan poco más de una hora; con DESC, evaluar los 9.6 millones de casos llevaría unos 84 días, y eso sin gradientes.

Por eso el test de convergencia era lo más importante de la fase. Es lo que permite usar una malla 130 veces más barata sabiendo qué se pierde.

**El criterio nuevo (D-044) se cumple.** Las 2,755 filas de validación de `fixed_shape` tardan **5.8 minutos** en una T4, con un límite de 10.

**La paridad sigue intacta, con un matiz que encontré aquí.** Comparé las métricas con las guardadas en el dataset. En el 99 % de las filas difieren menos de 2 × 10⁻⁵, pero una se iba a 5 × 10⁻⁴ en curvatura, por encima del 10⁻⁴ que exigimos en la Fase 2. La causa no son las métricas: al cargar las bobinas las redondeamos a 32 bits, y en una bobina muy picuda ese redondeo se amplifica. Con 64 bits, la diferencia máxima en curvatura es de 6 × 10⁻¹¹ en 2,741 filas. El redondeo queda por debajo de la tolerancia de strict (10⁻³), así que no cambia ninguna decisión.

## 8. Entrenamiento corto

**La pregunta.** Cambié cinco cosas de la pérdida a la vez: el desplazamiento de d_CC, la malla del campo, los pesos, el margen de curvatura y la protección. ¿Alguna estropea el aprendizaje?

**Cómo se hizo.** La misma ResMLP, los mismos datos y los mismos desplazamientos al azar con las dos pérdidas. Cinco máquinas, 3 seeds, 2,500 pasos de imitación y 4,000 con física, en una T4. Se puntúan 560 casos de validación con la malla oficial. Las dos redes de cada seed parten de los mismos pesos, así que solo cambia la pérdida.

| Media de 3 seeds | Pérdida vieja | Pérdida nueva | Diferencia [IC 95 %] |
|---|---|---|---|
| S | 0.328 | 0.329 | **+0.001 [−0.005, +0.007]** |
| Strict | 17.3 % | 16.8 % | −0.4 puntos [−1.4, +0.5] |
| Cumple d_CC | 85.5 % | 84.5 % | |
| Cumple d_CP | 80.5 % | 81.0 % | |
| Cumple curvatura | 97.0 % | 97.7 % | |
| Cumple campo | 17.6 % | 17.1 % | |
| Pasos descartados por NaN | 0 | 0 | |
| Tiempo total, con compilación y arranque | 219 s | 230 s | +5 % (por paso, 13–17 %: §3.4) |

![La diferencia entre las dos pérdidas. El criterio C6 pedía que el intervalo de S no llegara a la línea discontinua.](figures/fase4/f6_perdidas.png)

**Qué dice.** No hay daño: el peor extremo del intervalo es −0.005 y el límite era −0.03. **Tampoco hay mejora.** Ninguna diferencia se distingue de cero, y d_CC no se cumple más a menudo que antes.

**Por qué no contradice el punto ciego.** Estas redes han hecho el 4 % de un entrenamiento completo y todavía fallan sobre todo en el campo, unas 3 veces por encima de lo pedido. El punto ciego importa al final, cuando la red afina las distancias justo en el límite. Es lo que espero, no algo que haya medido: lo dirá el control de la Fase 5.

**Qué no es.** Con tan pocos pasos, estas notas no se pueden comparar con las de la Fase 2 ni sirven para elegir un modelo.

## 9. Decisiones

| ID | Decisión | De quién |
|---|---|---|
| D-044 | El criterio de velocidad pasa a ser: validación completa de `fixed_shape` en menos de 10 min en una T4, con la paridad intacta | Miguel |
| D-045 | En d_CC, la segunda bobina de cada par lleva su propio desplazamiento al azar. Matiza D-026 | Claude, con la medida de §3.3 |
| D-046 | Malla de la Fase 5: 80 puntos por bobina para el campo y el resto igual. Los pesos dejan de depender del número de puntos | Claude, dentro de los criterios fijados |
| D-047 | Márgenes de 4, 3, 3 y 15 % (d_CC, d_CP, curvatura, campo). Regla en geometría: error de malla + 2 % | Miguel; el test los confirma |
| D-048 | Protección contra colapsos: vigilar y penalizar desde el primer paso | Miguel aprobó la idea; los umbrales salen de los datos |

Todo vive en un solo archivo, `configs/fase5/loss.yaml`:

```yaml
margins: [1.04, 1.03, 0.97]       # d_CC, d_CP, curvatura
theta: 0.85                       # campo: penaliza desde el 85 % del objetivo
random_coil_origin: true          # D-026
random_partner_origin: true       # D-045
signed_plasma_distance: true      # D-027
grid: {coil: 80, spacing: 64, clearance: 64}
even_mesh: true                   # D-046
min_current: 0.15                 # D-048
min_length: 0.8
fresh: 0.0                        # sin plasmas inventados (D-036, D-037)
```

**La receta de la Fase 2 no cambia.** Las opciones nuevas están apagadas si no se piden. Un test fija sus números, y un entrenamiento de prueba de 200 pasos da pesos idénticos bit a bit con el código anterior y con el nuevo.

## 10. Hallazgos importantes

1. **La pérdida de la Fase 2 no veía buena parte de los fallos de d_CC.** De 16 predicciones que la incumplen, daba 11 por correctas. Parte del 16.5 % de fallos de d_CC de nuestra receta puede venir de ahí. No se sabrá cuánto hasta reentrenar.
2. **Los desplazamientos al azar solo arreglan lo que cambia con ellos.** Mover todos los puntos a la vez vigila cada curva entera, pero no la posición relativa de dos curvas. Vale para cualquier cantidad que compare dos objetos.
3. **El campo pesaba el doble con 8 bobinas que con 4,** sin que nadie lo hubiera decidido. En la Fase 2 no se notaba porque solo se entrenó con 5.
4. **Un paso suelto ve el error de campo un 6 % por debajo del real** (mediana). El margen del 15 % lo cubre.
5. **La malla intermedia aprueba de más,** entre 0.5 y 0.7 puntos de strict. Sirve para comparar copias de una misma red, no para publicar.
6. **El evaluador oficial también se deja cosas:** en un caso ve dos bobinas al doble de la distancia real.

### Errores cometidos y corregidos

- **Mi primer «valor real» no era el real.** El zoom se quedaba a medias cuando dos bobinas van casi paralelas. Lo vi porque una malla gruesa daba una distancia *menor* que la real, y eso es imposible. Lo corregí antes de lanzar el estudio, y ahora hay un test que lo vigila.
- **Mi primera malla era demasiado cara.** Propuse 96 puntos en el campo y en d_CC. Costaba entre un 50 y un 75 % más por paso, muy por encima del 25 % que me había puesto. En d_CC, además, sobraba.
- **Te dije que el origen aleatorio era «en cada bobina».** Era uno solo para todas. Esa imprecisión escondía justo el punto ciego.
- **Al comprobar la paridad supuse mal la malla.** Usé 200 puntos para la curvatura oficial, y son 401. Lo vi porque no coincidía casi ninguna fila.
- **Tres tests míos estaban mal planteados** y fallaron a la primera. Los reescribí con el valor exacto en lugar de aflojar la tolerancia.

## 11. Limitaciones

- **Los criterios no fueron una predicción a ciegas.** Antes de escribirlos ya había mirado 25 diseños de entrenamiento.
- **El criterio de d_CC se cumple por poco con 20 desplazamientos.** La medida principal da un 1.7 %, con un límite del 2 %. Con otros desplazamientos al azar sale entre 1.5 y 2.2 %, y en las referencias solas, un 2.7 %. Lo doy por bueno porque el error sigue bajando con los pasos (0.1 % tras 320) y un entrenamiento tiene 100,000. Con el campo no hice lo mismo, porque los picos falsos no desaparecen por muchos pasos que se den.
- **12 referencias por máquina** bastan para ver problemas grandes, no para dar un percentil fino de cada una.
- **Las 100 predicciones son de `fixed_shape`.** No existe todavía una red entrenada para las otras 16 máquinas. La Fase 5 puede cometer errores que aquí no hemos visto.
- **La malla de checkpoint se comprobó solo en `fixed_shape`.** Habrá que repetirlo en `variable_shape` con las primeras redes de la Fase 5.
- **La protección nunca se ha visto actuar en un entrenamiento real,** porque el problema no ha aparecido.

## 12. Qué cambia en la Fase 5

- Todas las redes entrenan con `configs/fase5/loss.yaml`. En un archivo de entrenamiento basta con `physics: {common: configs/fase5/loss.yaml, ...}`.
- Cada paso cuesta entre un 13 y un 17 % más en la pérdida. Sobre las 51–71 unidades previstas, son unas 7–12 más como mucho.
- **El control no será comparable paso a paso con la Fase 2:** cambian la pérdida, los datos y el número de máquinas. La comparación justa es entre redes de la Fase 5.
- En la etapa 0 falta llevar `train_seed` a varias máquinas; hoy solo entrena con 3 periodos.

## 13. Qué te toca a ti

- **Leer este informe** y decirme si algo no se entiende o no te convence. La fusión con `main` y la etiqueta `v0.3.0` esperan a eso.
- **Aplazado, sin fecha:** derivar a mano el campo de un filamento y la curvatura κ = |r′ × r″|/|r′|³, y los tests de Feynman de las fases 1 a 4. Son lo que te preguntarían en una entrevista.

## 14. Cómo reproducir

```bash
uv run python scripts/fase4/convergence.py sample                  # 304 diseños
uv run python scripts/fase4/convergence.py run                     # ~50 min
uv run python scripts/fase4/convergence.py steps --mesh recipe     # y fine, new
uv run python scripts/fase4/convergence.py patience                # ~2 min
uv run python scripts/fase4/convergence.py summary                 # cifras de §3
uv run python scripts/fase4/guard.py                               # §5
uv run python scripts/fase4/checkpoint_mesh.py --seed 0            # y 1, 2; luego --summary
# en una T4, con el repo instalado por scripts/colab/setup_gpu.sh:
python scripts/fase4/benchmark.py step --out OUT --used DIR
python scripts/fase4/benchmark.py evaluator --out OUT
python scripts/fase4/loss_check.py train --seed 0 --out OUT/check --used DIR
# de vuelta en local:
uv run python scripts/fase4/loss_check.py summary --out OUT/check
uv run python scripts/fase4/figures.py
uv run python scripts/fase1/build_report_pdf.py docs/reports/04_fase4_informe.md
```

El estudio necesita los checkpoints de la Fase 2 y las máscaras de `outputs/fase5/lamina/`, que solo están en local. Las cifras quedan en `docs/reports/figures/fase4/numbers_*.json`.

## 15. Glosario

- **Batch o lote:** casos que se procesan juntos en un paso (96).
- **Biot–Savart:** ley que da el campo magnético de una corriente. Se calcula sumando el efecto de cada trozo de bobina.
- **Checkpoint:** copia guardada de la red durante el entrenamiento.
- **Convergencia:** al refinar la malla, el resultado deja de cambiar.
- **Cuadratura:** aproximar una integral con una suma sobre puntos.
- **d_CC, d_CP:** distancia mínima entre bobinas y entre bobina y plasma, en radios menores.
- **Desplazamiento (origen aleatorio):** fracción del hueco entre puntos que se mueve la malla en cada paso.
- **ε (error de campo):** máximo de |B·n|/|B| sobre la superficie del plasma.
- **Error de un paso / error que queda:** lo que no ve un desplazamiento suelto / lo que no se ve ni juntando muchos.
- **Gradiente:** dirección en la que hay que cambiar los pesos para bajar la pérdida.
- **κ (curvatura):** inverso del radio de giro de la bobina en cada punto.
- **Malla:** aquí, la lista de puntos donde se mide.
- **Máquina:** combinación de periodos y bobinas (N_FP, N_C). Hay 17 en `variable_shape`.
- **Margen:** distancia al límite desde la que empieza la penalización.
- **Percentil 95:** valor que solo supera el 5 % de los casos.
- **Receta:** nuestra mejor red pura de la Fase 2, con D-026 y D-027.
- **S y strict:** nota suave (0 a 1) y cumplimiento de los cuatro requisitos con tolerancia 10⁻³.
- **Seed:** semilla aleatoria de un entrenamiento.
