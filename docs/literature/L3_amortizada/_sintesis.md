# L3 — Optimización amortizada: síntesis

Fichas: `amos2022_tutorial`, `cremer2018_hueco`, `zhang2022_generalizacion`, `park2022_primal_dual`, `donti2021_dc3`, `nguyen2026_etiquetas_baratas`,
`holl2021_actualizacion_fisica`. Las menciones sin ficha se leyeron en las secciones que se citan. Lo marcado con **[inf.]** es inferencia nuestra.

## 1. Conclusiones

1. **Antes de elegir técnica hay que saber qué parte del hueco tenemos.** La literatura distingue dos: que la red no resuelva ni los datos de entrenamiento (capacidad,
   optimización) o que no generalice a fronteras nuevas. Se arreglan de formas distintas.
2. **Nuestros registros apuntan a la generalización [inf.].** En entrenamiento ε se cumple en la instancia mediana; en validación, no (§3). Es un indicio, no una prueba: E1 lo mide en ~1 h de T4.
3. **Si se confirma, lo primero es ampliar las fronteras, no la red ni la pérdida.** La pérdida física no necesita etiquetas, y hay plasmas reales sin usar: unos
   17,500 distintos con N_FP = 3 y parecidos a los usados (§3.1), frente a los 5,808 con los que entrenamos.
4. **A la pérdida no parece faltarle un Lagrangiano aumentado [inf.].** Su ventaja clásica aparece cuando un objetivo tira hacia fuera de las restricciones. Aquí casi no lo hay.
5. **Las restricciones duras tipo DC3 no son puras en nuestro caso**: corregir ε, d_CC, d_CP o κ exige evaluar física en el grafo. Sí valen como profesoras al entrenar.
6. **No hemos encontrado ninguna ley de escala del hueco con pérdida por objetivo y un solo pase.** Lo más cercano es supervisado y en redes eléctricas.

## 2. Respuestas a las preguntas

### 2.1 ¿Cómo se cierra el hueco sin iterar en inferencia?

| Vía | Evidencia | Qué ataca | Estado en nuestra receta |
|---|---|---|---|
| Más entradas sin etiquetar | Zhang Fig. 3 y 4: α = 0.5 de sintéticas gana a 0 y a 1 | Generalización | Parcial: 50 % de mezclas de dos fronteras |
| Red mayor | Cremer Tabla 3: 4.22 → 3.09 en Fashion, en entrenamiento; en validación se sobreajusta (Fig. 3) | Capacidad | 7.3 M; caben unos 13 M en float32 en 50 MiB |
| Paso de segundo orden como objetivo | Holl Fig. 6 y 7: 2–10 veces mejor que Adam a 5,000–20,000 iteraciones, medido en la solución | Condicionamiento | No |
| Soluciones refinadas como etiquetas | SPIN (`kolotouros2019learning`, Tabla 1): 66.3 mm con ajustes fijos → 59.2 mm con el optimizador en el bucle | Optimización, multimodalidad | No |
| Primal-dual o ALM | Park Tabla 1: 0.176 % frente a 0.680 % de la penalización | Equilibrio objetivo–restricción | No; beneficio dudoso aquí |
| Parar el MSE por mérito | Nguyen Tabla A.3 | Inicialización | No; 3,000 pasos fijos |
| Endurecer restricciones poco a poco | `li2025homotopy`, Tabla I: violación media 0.0017–0.0027 frente a 0.0036 en AC-OPF de 30 nodos | Mínimos locales | No |
| Más pasos | Solo evidencia supervisada (§2.3) | Optimización | 100,000 pasos |

SPIN y Holl son la misma idea con distinto esfuerzo: partir de la predicción, mejorarla con un optimizador y usar el resultado como etiqueta. En ambos el objetivo queda cerca de
la predicción, y eso evita promediar soluciones distintas. Es la diferencia con nuestra regresión a la referencia DESC.

### 2.2 Pérdida por objetivo frente a regresión, y combinarlas
- **No hay ganador universal.** En los QP de Park, los supervisados tienen buen objetivo pero violan más. En AC-OPF, la regresión con penalización obtiene menor hueco que PDL
  (0.05 % frente a 0.21 %), con violación parecida (Tabla 3).
- En un problema no convexo difícil, la regresión sola fracasa aun con buenas etiquetas (Nguyen, Tabla 1).
- Con soluciones múltiples o inestables, la regresión sufre. Generar etiquetas coherentes entre instancias vecinas baja la violación en OPF de 1.33 a 0.002 en 118 nodos (`kotary2021learning`, Tabla 2).
- **Combinar por fases gana a mezclar** en el único estudio directo que encontramos (Nguyen, Tabla A.1; un problema, 800 etiquetas malas).
- En diseño estructural, entrenar a través del simulador da un error de forma de 3.0 frente a 0.8 de optimizar caso a caso en cáscaras, y 0.6 frente a 0.3 en torres con inicio experto
  (`pastrana2024realtime`, Tablas 1 y 2). El hueco existe también con física exacta en la pérdida.
- Encaje: nuestra medida es más extrema. MSE da ≤ 0.12 % de strict en sanos; la receta física, 32.3 %.

### 2.3 ¿Cómo escala el hueco?
Fuente principal: `liu2026scaling` (AC-OPF de 118 nodos, supervisado, 100–40,000 muestras) y `liu2026mlopfbench` (mismo problema, 1,000–35,000).

| Recurso | Error de predicción | Violaciones |
|---|---|---|
| Datos D | D^−0.39 | más lento: D^−0.21 en potencia activa y D^−0.03 en reactiva |
| Cómputo C | C^−0.25, ajuste flojo (R² = 0.6) | no da ley |
| Tamaño de red, con datos fijos | irregular: 4×512 peor que 4×128 (0.310 frente a 0.206 %) con casi 5 veces más cómputo | — |
| Épocas | se aplana: 0.21 % a 1,500 y 0.22 % a 5,000 | — |

- **[inf.] Orden de magnitud, si esos exponentes valieran aquí:** reducir el error a la mitad pediría ~16 veces más cómputo, o ~6 veces más datos. Añadir 17,500 fronteras a 5,808 es ×4, que con ese exponente dejaría el error en ~0.58.
  El supuesto es fuerte: otro dominio, otra pérdida, y allí las violaciones mejoran más despacio que el error.
- **Datos propios, dos puntos y 1 seed:** de 20,000 a 100,000 pasos, la mediana de ε/objetivo en validación bajó de 1.60 a 1.26 y strict subió de 32.8 a 40.6 %. No basta para extrapolar.
- Margossian y Blei (`margossian2023amortized`) demuestran que, si dos entradas iguales para la red piden salidas distintas, ninguna capacidad cierra el hueco. En nuestro caso la entrada es completa
  (frontera y requisitos), así que ese obstáculo no se aplica. La dificultad que queda es que el mapa puede tener saltos entre familias de soluciones.

### 2.4 ¿Las restricciones duras son compatibles con un modelo puro?

| Método | Qué hace en inferencia | ¿Puro aquí? |
|---|---|---|
| Sigmoides o cotas de salida | operación fija | Sí, pero no garantiza ninguna de las cuatro métricas |
| HardNet afín (`min2024hardnet`) | proyección cerrada sobre restricciones **afines** | Sí como operación; nuestras restricciones no son afines |
| DC3, FSNet | pasos de gradiente sobre la violación | No: evalúa física |
| Deep ALM (`kotary2024deepalm`) | la red da los duales y se **minimiza** para obtener la solución | No |
| Unrolling (`monga2019unrolling`, `chen2021l2o`) | cada capa es una iteración que usa el problema | No, si la capa evalúa Biot–Savart |

El survey de Chen et al. muestra lo que se pierde: 16 capas con estructura del algoritmo alcanzan la precisión de cientos de iteraciones de FISTA en LASSO, y los modelos sin esa estructura
quedan lejos (§4.1). Es un argumento a favor del Track B, no de nuestra línea.

### 2.5 ¿Qué le falta a nuestra receta?

| Posible carencia | Veredicto |
|---|---|
| Fronteras de entrenamiento variadas y realistas | **La más probable** (§3) |
| Requisitos alcanzables en las fronteras inventadas | Probable: hoy heredan los de otra frontera |
| Dirección de segundo orden por instancia | Posible; efecto incierto |
| Más pasos | Posible; probar después de ampliar datos |
| Multiplicadores por instancia | Poco probable |
| Quitar el ancla, parar el MSE por S | Efecto pequeño esperado |
| Hinge lineal en vez de cuadrático | Poco probable: ayuda cerca del límite, y solo el 4 % de los fallos de ε está ahí |

## 3. Encaje con nuestros resultados medidos

Mediana del término de campo en entrenamiento (0 = ε por debajo del 85 % del objetivo) y de ε/objetivo en las 512 instancias de validación, leídas de los `log.jsonl` locales:

| Entrenamiento | Campo, entrenamiento | ε/objetivo, validación |
|---|---|---|
| Sin mezcla, 20,000 pasos (1 seed) | 0.012 | 1.77 |
| 25 % de mezcla, 20,000 (1 seed) | 0.086 | 1.59 |
| 50 % de mezcla, 20,000 (1 seed) | 1.36 | 1.60 |
| 50 % de mezcla, 100,000 (6 entrenamientos) | 0.001–0.004 | 1.19–1.30 |

- Un término de 0.012 implica ε ≤ 0.96 del objetivo en la rejilla de entrenamiento. Sin mezcla, la red **ya resuelve la mediana de lo que ve** y falla en lo que no ve.
- La pérdida media sigue en 1.1–1.2 a los 100,000 pasos, con la mediana casi a cero: una parte del batch se queda sin resolver. Lo razonable es que sean las fronteras mezcladas, quizá
  con requisitos imposibles. No está medido.
- Esto explicaría también que las seeds fallen en las mismas instancias: son las fronteras mal cubiertas por los datos. Multimodalidad y dificultad física son explicaciones alternativas.
- **Cautelas:** se mezclan objetivos sanos y degenerados, la rejilla de entrenamiento es gruesa (512 puntos) y las medianas son por batch.

### 3.1 Recuento de fronteras sin usar (nuestro, sobre la copia local de ConStellaration)

| Conjunto, N_FP = 3 | Fronteras |
|---|---|
| Entrenamiento propio de `fixed_shape` | 5,808 |
| Usadas por CoilStellaration en total | 6,529 |
| No usadas | 75,514 |
| No usadas, dentro del rango 1–99 % de las usadas en siete métricas | 27,192 |
| De estas, distintas (más de 0.012 en norma de coeficientes; es el percentil 5 de distancia entre vecinas usadas) | 17,501 |
| Con un umbral más exigente, 0.024 (percentil 25) | 13,715 |

Se parecen a las usadas: de las 27,192, 25,468 están tan cerca de una usada como el 95 % de las usadas entre sí. Siete son casi idénticas a una usada (distancia menor de 0.001). Guion: `count.py`, en
`data/literature/L3_amortizada/` (solo local).

## 4. El mejor caso en contra

**Idea principal:** el hueco se cierra entrenando mejor (más fronteras, mejores direcciones), sin tocar la inferencia.

1. **La precisión puede ser el límite del enfoque.** Amos (§5.4) incluye los dominios que exigen soluciones precisas entre los casos donde la amortización suele fracasar.
2. **Las restricciones escalan peor que el error** (Liu et al.). Más datos podrían acercar las bobinas sin cruzar el umbral strict.
3. **Parecerse también juega en contra.** Si las fronteras nuevas están tan cerca de las usadas, quizá aporten poco sobre las mezclas. Y no sabemos con qué criterio descartó Proxima las no usadas: pueden
   ser plasmas para los que no hay buenas bobinas.
4. **Sin etiquetas no hay requisitos factibles garantizados.** Hay que inventarlos, y un mal reparto enseña tareas imposibles o triviales.
5. **Ya mezclamos fronteras y la ganancia en strict fue pequeña**: 30.3, 33.6 y 32.8 % con 0, 25 y 50 %, dentro del error.
6. **Contra el paso de segundo orden:** `even full` fue peor (1 seed) y los propios autores avisan de que puede mejorar la solución sin mejorar la pérdida.
7. **Los mejores modelos puros públicos fallan en lo mismo.** Si el fallo fuera por cobertura de datos, todos comparten los datos, así que no lo desmiente. Pero tampoco lo demuestra.

## 5. Experimentos propuestos para la Fase 5

Todos son puros, sin cambios en ONNX. Métrica: strict y S en **sanos** de `val-full`, más la mediana de ε/objetivo en sanos. Sin usar `test`.

### E1. Dónde está el hueco (primero; decide el resto)
- **Hipótesis:** la red cumple en fronteras de entrenamiento mucho más que en validación.
- **Qué:** evaluar los 3 checkpoints actuales en 2,000 filas de entrenamiento, 2,000 mezclas y validación. Además, optimizar las 230 salidas con nuestra pérdida en 200 fallos de validación,
  con Adam y con LM.
- **Control:** misma proporción por estrato y mismo evaluador. **Coste:** ~1–1.5 h de T4, 0 entrenamientos (estimado a 0.1 s por instancia).
- **Decisión:** strict en sanos de entrenamiento ≥ 2 × validación → E2. Parecidos → E3 y más capacidad. Si Adam no llega a strict partiendo de la red y LM sí → E3 sube de prioridad.

### E2. Fronteras reales sin etiquetar
- **Hipótesis:** con ~4 veces más fronteras distintas, ε baja en validación.
- **Cambio:** la mitad `fresh` del batch toma fronteras de ConStellaration con N_FP = 3 no usadas (~17,500 distintas) y mezclas entre ellas. Requisitos: los de una fila de la
  frontera etiquetada más cercana.
- **Control:** receta actual (D-026/D-027), misma red de 7.3 M, mismos pasos, mismo 50 %.
- **Coste:** 1 seed de criba y 2 más: 3 × 75 min.
- **Antes:** quitar casi duplicados de evaluación y validación; confirmar con los organizadores o en las reglas que se admiten entradas externas.
- **Abandono:** menos de 3 puntos de strict y menos de un 10 % de reducción del exceso mediano de ε. Variante si hay señal: escalar ε_max de ×2 a ×1 durante el primer tercio (homotopía).

### E3. Objetivo LM en el bucle
- **Hipótesis:** una dirección de segundo orden por instancia baja ε más que Adam en el mismo tiempo.
- **Cambio:** el gradiente respecto a las salidas se sustituye por un paso LM amortiguado y acotado sobre los hinges; la red aprende hacia `salida + paso`, constante.
- **Control:** misma red y datos, a igual tiempo de T4 y a iguales pasos.
- **Coste:** medir 100 pasos primero. Con un tope de 2 veces el tiempo actual, 3 × 150 min. Si el paso cuesta más de 4 veces, calcularlo cada k pasos y guardar el mejor (SPIN).
- **Abandono:** en 1 seed y a igual tiempo, la mediana de ε/objetivo en validación no baja.

### E4. Curva de pasos (después de E2)
- **Hipótesis:** con datos suficientes, 300,000 pasos siguen bajando ε.
- **Cambio:** solo `steps`, 100,000 → 300,000, con el calendario estirado. Ancho de la red, en un segundo paso y con control de igual cómputo.
- **Control:** misma red a 100,000 pasos. **Coste:** 3 × 225 min (unas 11 h, más de un tercio de la cuota semanal).
- **Abandono:** menos de un 10 % de reducción del exceso mediano de ε en 1 seed.

**Orden:** E1 → E2 o E3 según el resultado → E4. Aplazados: multiplicadores por instancia y quitar el ancla.

## 6. Lo que no hemos podido establecer
- Ningún trabajo encontrado mide el hueco frente a red, datos y pasos con pérdida por objetivo en un solo pase.
- No encontramos comparaciones de hinge lineal y cuadrático en este contexto.
- El coste real del paso LM dentro del entrenamiento es desconocido hasta medirlo.

## 7. Apuestas A1–A8

| Apuesta | Efecto de estas fichas |
|---|---|
| A1 | Neutral. Es la condición para todo lo demás |
| A2 | **Apoyada** (Amos, Nguyen, Park). Falta variedad de fronteras, no un Lagrangiano |
| A3 | Sin evidencia nueva |
| A4 | **Apoyada en «datos por física»** (Zhang). El reetiquetado importa sobre todo para dar requisitos alcanzables a fronteras sin etiqueta |
| A5 | No se prueba aquí. La pérdida por objetivo tolera soluciones múltiples (Amos); si E1 confirma la generalización, A5 pierde prioridad. A favor: el 0.14 % de Park en QCQP es el mejor de 10 modelos |
| A6 | Neutral. Las cotas por construcción son puras, pero no cubren ε |
| A7 | Sin evidencia nueva |
| A8 | Apoyada como **híbrido** (DC3, unrolling). Su optimizador es reutilizable como profesor en E3 |
