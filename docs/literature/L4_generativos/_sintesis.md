# L4 — Generativos y multi-hipótesis (A5): síntesis

Fichas: `rupprecht2017_multihipotesis`, `letzelter2023_selector_aprendido`, `li2026_cabezas_con_fisica`, `ding2025_difusion_infactible`, `zhang2025_destilacion_con_fisica`,
`geng2025_meanflow`, `padidar2025_difusion_stellarators`. Las menciones sin ficha se leyeron en las secciones que se citan. **[inf.]** = inferencia nuestra.
Las cuentas propias (§3) usan resultados de validación ya guardados; `test` no se ha tocado. Guiones: `oracle.py` y `e6.py` en `data/literature/L4_generativos/` (solo local).

## 1. Conclusiones

1. **Recomendación: bajar A5 de prioridad.** Detrás de datos nuevos por física (A4). No entrenar un generativo en la Fase 5. Cabezas múltiples, solo si pasan una puerta barata (E1).
2. **Con lo que tenemos, elegir rinde poco.** El mejor de 6 seeds, elegido por un oráculo, sube strict sano de 30.4 a 35.8 %: +5.4 puntos [4.5, 7.0]. No llega a los 10 de nuestra puerta.
3. **El límite principal es la generalización.** El mismo modelo cumple en el 65.7 % de las filas de entrenamiento sanas y en el 31.7 % de las de validación. Con una sola hipótesis.
4. **Un selector sin física tendría que predecir las métricas con un error de ~5 %.** Con un 20 % se pierden dos tercios de la ganancia.
5. **Un generativo entrenado con las bobinas DESC apunta al borde del conjunto válido.** Quita el promedio de modos, pero no la falta de precisión.
6. **Sí se puede entrenar un generador de un paso con pérdida física.** Sin la distribución de datos, eso es nuestra receta con ruido añadido.
7. Lo que se ha medido son seeds de una misma receta. **No descarta** cabezas entrenadas para ser distintas; baja su probabilidad de éxito.

## 2. Respuestas a las preguntas

### 2.1 ¿Compensa A5 si la pérdida física ya elige un modo?
- El motivo clásico es no promediar soluciones (`rupprecht2017learning`, Teorema 1). Nuestra pérdida no mira la solución de referencia, así que no promedia. Ren et al.
  (`ren2020benchmarking`, §2 y §6.1) describen lo mismo: entrenar a través de un modelo directo (allí, aprendido) se queda con una solución. Fue la mejor de las opciones rápidas cuando solo se podían probar pocos candidatos.
- Queda un motivo distinto: **los saltos**. Si la mejor familia de bobinas cambia de golpe entre dos plasmas parecidos, una red continua pasa por el medio y falla. `zou2024policy` lo demuestra
  para ciertos problemas de control (resumen). Aquí no está medido; E1 lo mira.
- Donde las cabezas con física sí ganan mucho (`li2026physics`), hay 4 variables de diseño, ramas conocidas y verificación final con física.

### 2.2 ¿Los generativos de pocos pasos llegan a ~1 mm?
- **No hemos encontrado evidencia.** Los trabajos de pocos pasos miden FID, que compara conjuntos de imágenes y no la precisión de una salida.
- Dos soluciones de una frontera distan 0.59 a ≈ 65 mm. Strict tolera 0.05–0.5 mm: un 0.1–0.8 % de esa dispersión. S ≈ 0.9, 1.5 mm, un 2 % **[inf.]**.
- La difusión para plasmas de stellarator, con más de 300,000 ejemplos y sin física, deja ι a menos del 12 % de lo pedido el 75 % de las veces (`padidar2025diffusion`, §3.1).
- **El borde es peor que el ruido.** Un flujo rectificado supervisado da 0 % de soluciones factibles en 3 de 5 problemas, aun con 64 muestras (`ding2025diffusion`, Tabla 2). Nuestra referencia está
  en el borde de las cuatro restricciones a la vez.
- A favor: en problemas pequeños el flow matching gana a otras familias, y su error baja con los datos. Con 6 variables, 0.052 con 100 ejemplos y 0.0029 con 100,000
  (`kruger2026how`, Tabla 4). Sale un exponente de ~0.42 **[inf.]**: también los generativos necesitan datos.

### 2.3 ¿Se puede entrenar con pérdida física diferenciable de un paso?
- **Sí.** PIDDM evalúa la física en la salida final del generador de un paso: error 0.226 frente a 1.642 destilando sin física (`zhang2025physics`, Tablas 1 y 6).
- No conviene evaluar la física en la predicción intermedia de una difusión: es una media de muestras, y su física no vale.
- `li2026one` (resumen) propone una variante de un paso sin destilación por etapas, también para optimización topológica.
- **Riesgo:** maximizar una recompensa diferenciable acaba en salidas casi iguales; pasó en DRaFT, y ni el *dropout* ni premiar la diferencia lo arreglaron (`clark2023directly`, §5.1 y apéndice B.8).
- Apretar la física empeora la imitación de los datos (`baldan2025physics`, Tabla 2). A nosotros la imitación nos da igual, y ese es el problema: sin ella nada sostiene la diversidad **[inf.]**.

### 2.4 ¿Cómo se evita que las cabezas colapsen o no aprendan?

| Remedio | Evidencia | Pega |
|---|---|---|
| Peso fijo ε para las perdedoras | `rupprecht2017learning`, §3.3 (ε = 0.05) | Sesgo hacia la media, incompatible con nuestra tolerancia si no se apaga |
| **Temperatura que baja a cero** | `perera2024annealed`, Tabla 3: menos variación entre seeds. `xu2024annealed`, Tabla II: 5–42 % menos trayectorias falladas. `castres2026compote` (resumen) | Otro calendario que ajustar; enfriar despacio |
| Zonas asignadas por construcción | `li2026physics`, §IV.A | Hay que conocer los modos |
| Penalizar la cercanía | `sharony2024learning`, Tabla 1: sola no basta; con WTA ayuda a veces | Peso que ajustar |
| Muchas cabezas y podar | `xu2024annealed`, Tabla III: 64 cabezas y poda quedan por debajo de 6 con temperatura | Más física por paso |

**Recomendación [inf.]:** pérdida física por cabeza, reparto suave con temperatura a cero y desempate por la violación máxima. Vigilar cuántas veces gana cada cabeza en validación
(`letzelter2023resilient`, B.1) y la distancia entre cabezas en mm. La ganadora se elige por instancia con un subconjunto de puntos; el gradiente completo, solo para ella al final.

### 2.5 ¿ONNX y cuántas evaluaciones?
- Cabezas y selector: capas densas, `ArgMin` y `Gather`. Generativo: pasos desenrollados, ruidos fijos como constantes, sin `Loop` ni generador aleatorio. El `jvp` de MeanFlow solo se usa al entrenar.
- **Tamaño:** 7.3 M de parámetros son 27.8 MiB en float32. Tres redes separadas no caben (83.5 MiB) y en fp16 sí (41.8 MiB). Ocho cabezas sobre un tronco añaden ~1.2 M de parámetros.
- fp16 hay que validarlo: el redondeo de pesos puede mover las bobinas en una escala que importa para strict.
- **Propuesta para el Track A:** una evaluación como resultado principal; hasta 4 si se declaran. Siempre con número de evaluaciones, K, parámetros y latencia. Cumple D-024 porque no hay física ni datos
  en el grafo. El reglamento habla de «un solo pase»: un generativo de 4 pasos es defendible, pero discutible.
- **Frontera con lo híbrido:** un selector que evalúe Biot–Savart es híbrido. Uno que lo aproxime con una red es puro según D-024; hay que describirlo igualmente.

## 3. La cuenta del selector

### 3.1 Fórmula
Sea O la fracción de instancias en las que acierta **al menos una** hipótesis, A aquella en la que aciertan **todas**, y q la probabilidad de que el selector elija una buena cuando hay de los dos tipos:

`strict = A + q · (O − A)`

Elegir al azar no da q = 0, sino la fracción media de buenas en los casos reñidos. El selector no puede pasar de O.

### 3.2 Con nuestras seeds (objetivos sanos de `val-full`, 2,299 instancias, 257 fronteras)

| K (6 seeds de las dos versiones) | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Strict del oráculo (%) | 30.4 | 32.9 | 34.1 | 34.9 | 35.4 | 35.8 |
| Si las seeds fueran independientes (%) | 30.4 | 51.6 | 66.3 | 76.6 | 83.7 | 88.7 |
| S del oráculo | 0.597 | 0.632 | 0.649 | 0.659 | 0.667 | 0.673 |

- Aciertan las 6 en el 24.9 % y ninguna en el 64.2 %. **Solo el 10.9 % está en juego.** Correlación de aciertos entre seeds: 0.885.
- El azar ya da q = 0.50 en ese 10.9 %. Para ganar 3 puntos de media, q tendría que ser **0.78**. Con solo las 3 seeds de la receta actual, **0.94**.
- ε/objetivo mediano: 1.43 con una seed y 1.24 con la mejor de 6. La seed explica el 3 % de la varianza de log(ε/objetivo).
- Por estratos, de la media al oráculo: tight 6.6 → 10.1 %; medium 26.3 → 34.4 %; loose 87.9 → 92.5 %.

### 3.3 Cómo de bueno tiene que ser el selector
Simulación: el selector ve las cuatro métricas reales de cada hipótesis con ruido relativo independiente y elige la de menor violación máxima.

| Error relativo del selector | 0 | 2 % | 5 % | 10 % | 20 % | 40 % |
|---|---|---|---|---|---|---|
| Strict, 6 seeds (%) | 35.8 | 35.7 | 35.1 | 33.8 | 32.2 | 31.3 |
| q en casos reñidos | 1.00 | 0.98 | 0.93 | 0.81 | 0.67 | 0.58 |

Si los errores del selector se parecen entre hipótesis de una instancia, se cancelan en parte: la tabla es pesimista en eso. Es optimista en que el ruido no tiene sesgo.

### 3.4 Con hipótesis diseñadas para ser distintas (supuestos, no medidas)
Las cabezas se especializan: A baja y casi todo depende del selector. Punto de partida, 31.1 %.

| O | A | q para empatar | q para +3 puntos | q para +10 puntos |
|---|---|---|---|---|
| 45 % | 15 % | 0.54 | 0.64 | 0.87 |
| 45 % | 5 % | 0.65 | 0.73 | 0.90 |
| 60 % | 5 % | 0.48 | 0.53 | 0.66 |

**Sin un oráculo de 45 % o más, no merece la pena construir el selector.** En `li2026physics`, el 95–97 % es de oráculo con verificación física; elegir al azar daría ~53 % **[inf.]**.

### 3.5 Entrenamiento frente a validación
Lectura provisional nuestra de los ficheros del diagnóstico E6 (seed 1, 600 filas de entrenamiento sanas, rejilla oficial, reponderadas a la mezcla de estratos de validación). El informe oficial es el de la Fase 3.

| | Strict | S | ε/objetivo mediano | tight | medium | loose |
|---|---|---|---|---|---|---|
| Entrenamiento | 65.7 % [62.0, 69.3] | 0.918 | 0.83 | 48.8 % | 69.2 % | 94.7 % |
| Validación | 31.7 % [28.3, 35.0] | 0.609 | 1.41 | 7.8 % | 28.2 % | 88.2 % |

Son 34 puntos. El criterio fijado de antemano pone la generalización como límite a partir de 15.

## 4. Qué cambia para A5 si el límite es la generalización
- **Una hipótesis basta para ajustar lo visto**: dos de cada tres filas. La multimodalidad no impide representar soluciones; como mucho estorba para aprender un mapa que se extienda bien.
- K cabezas sobre el mismo tronco ven las mismas 5,808 fronteras y no aportan información nueva. Con WTA, cada cabeza aprende además de menos ejemplos.
- Bastek et al. (`bastek2024physics`, resumen) ven que la pérdida física reduce el sobreajuste de su difusión. La nuestra ya la usa y la brecha sigue ahí.
- **Las seeds fallan juntas en lo nuevo**, como se espera si lo que falta son datos. También encajaría con plasmas intrínsecamente difíciles, aunque la referencia DESC demuestra que tienen solución.
- **El selector sufre el mismo problema**: en entrenamiento verá un 66 % de aciertos y en uso, un 32 %. Hay que entrenarlo con fronteras que los generadores no hayan visto.
- **A favor de A5:** si la red elige familias distintas para plasmas vecinos, memoriza en vez de aprender una regla. Entonces multimodalidad y mala generalización serían el mismo problema. La cura más directa sería una
  elección *coherente* de familia, no K cabezas.

## 5. Ventajas y desventajas

| Opción | A favor | En contra |
|---|---|---|
| K cabezas WTA + selector | Un pase, pocos parámetros, pérdida física directa | Selector exigente; física × K al entrenar; diversidad sin garantía |
| Varias seeds + selector | Ya entrenadas | Máximo +5.4 puntos; tamaño |
| Flow matching o MeanFlow con DESC | No promedia; un entrenamiento | Apunta al borde; precisión sin demostrar; hereda la falta de datos |
| Un paso con física y ruido | Precisión como la receta | Puede ignorar el ruido; no mejora a las cabezas sin selector |
| Más datos por física (A4) | Ataca lo medido; sin cambios en ONNX | Requisitos alcanzables por inventar (L3) |

## 6. El mejor caso en contra
**Contra A5:**
1. Puerta previa sin superar: +5.4 puntos con oráculo, por debajo de 10. Un selector con un 10–20 % de error dejaría entre 2 y 3 (§3.3).
2. La brecha de 34 puntos entre entrenamiento y validación aparece con una sola hipótesis.
3. El fallo típico no es reñido: el ε mediano excede el objetivo en un 43 % (85–91 % si solo se cuentan los fallos) y la variación entre seeds es de ~11 %. Buscar entre variantes así exigiría unas 2,000 por instancia (cálculo gaussiano grueso) **[inf.]**.
4. Triplica el trabajo: generadores, selector y datos fuera de muestra para el selector.

**Contra nuestra recomendación:**
1. Seis seeds de la misma receta no son hipótesis diversas. En `letzelter2023resilient` (Tabla 1, D2) y `sharony2024learning` (Tabla 1), cabezas con WTA superan con claridad a redes independientes
   (mejor hipótesis: 6.53 frente a 16.91 de error; coste medio en conducción, con elección por la función objetivo: 30.2 frente a 47.2).
2. Todas las seeds parten de la misma regresión MSE de 3,000 pasos, que puede fijar la misma familia mala. No está medido.
3. Nadie ha publicado un puro con varias hipótesis en este benchmark: el resultado negativo también tendría valor.

## 7. Experimentos propuestos (Fase 5)
Métrica: strict y S en **sanos** de `val-full`. Siempre se informan oráculo, azar y selector por separado.

### E1. ¿Familia equivocada o imprecisión? (puerta; sin entrenar)
- **Hipótesis:** en los fallos, la red está en una familia correcta y le falta precisión.
- **Qué:** en 200 fallos de validación, optimizar con LM desde (a) la predicción y (b) las bobinas de las 4 fronteras de entrenamiento más cercanas. Medir si llega a strict y los mm recorridos. Medir también
  la distancia entre seeds. Aprovecha los diagnósticos E4 y E5 ya planeados; solo se añade (b).
- **Control:** las mismas instancias y el mismo número de iteraciones. **Coste:** 0 entrenamientos, ~1–2 h de T4 (estimado).
- **Abandono de A5:** (a) llega a strict en ≥ 80 % con un recorrido muy por debajo de los 65 mm que separan soluciones. **Sigue viva** si (b) resuelve ≥ 10 puntos más que (a).

### E2. Selector sin física, fuera de línea (solo si E1 la deja viva o E3 pasa)
- **Hipótesis:** una red de ~1–2 M de parámetros predice las cuatro métricas de una bobina en fronteras nuevas con ≤ 5 % de error.
- **Cambio:** entrenarla con predicciones, perturbaciones y referencias, etiquetadas con `coilgen.physics`; validación con fronteras que ni el selector ni los generadores hayan visto.
- **Control:** elegir al azar entre las mismas hipótesis. **Coste:** ~1 unidad de 75 min más la generación de etiquetas (por medir).
- **Abandono:** error relativo mediano de ε > 10 %, o q < 0.78 en los casos reñidos de las 6 seeds.

### E3. Cuatro cabezas con temperatura (solo si E1 la deja viva)
- **Hipótesis:** entrenadas para repartirse el trabajo, cuatro cabezas superan en ≥ 10 puntos el strict de una, con oráculo.
- **Cambio:** desde el checkpoint actual, replicar la última capa 4 veces con perturbación y seguir 30,000 pasos con pérdida física y temperatura a cero.
- **Control:** mismo checkpoint, una cabeza con la última parte ensanchada hasta igualar parámetros, y el mismo tiempo de T4.
- **Coste:** hasta 1.2 unidades por seed y otro tanto de control, si la física domina el tiempo. 1 seed de criba (~3 h en total) y 2 más si pasa.
- **Abandono:** oráculo < 10 puntos sobre el control, o una cabeza gana > 80 % de las veces. Sin selector no se presenta como mejora.

### E4. Generador de un paso con ruido (aplazado)
- **Hipótesis:** K ruidos fijos dan más diversidad útil que K cabezas con los mismos parámetros.
- **Cambio:** `f(frontera, requisitos, z)` con pérdida física en la salida; profesor MeanFlow solo si el ruido se ignora.
- **Control:** E3. **Coste:** 3–5 unidades por seed (estimado). **Condición:** E3 con oráculo ≥ 45 % y E2 superado. **Abandono:** oráculo no mejor que E3.

**Orden:** primero los datos nuevos por física de L3 (su E2). En paralelo, nuestro E1, que es barato. E3 y E2 solo si E1 lo justifica. Repetir la tabla de §3.2 con los modelos que salgan de los datos nuevos: si la
generalización mejora y aún quedan fallos, A5 vuelve a tener sentido.

## 8. Lo que no hemos podido establecer
- No encontramos ningún generativo de **bobinas** de stellarator, ni errores en mm de modelos de pocos pasos.
- Ningún trabajo leído da el acierto de un selector aprendido quedándose con **una** hipótesis, con la mejor de K al lado, en un problema de diseño con tolerancias.
- Guzman-Rivera et al. (NeurIPS 2012, *Multiple Choice Learning*) y Liang y Chen (ICLR 2024, flujo rectificado para optimización con varias soluciones) se consultaron en las actas oficiales, pero no tienen DOI ni arXiv
  que hayamos encontrado. No están en `refs.bib` porque el verificador no puede comprobarlos, y no sostienen ninguna conclusión.

## 9. Apuestas A1–A8

| Apuesta | Efecto de estas fichas |
|---|---|
| A1 | Apoyada: sin métricas diferenciables no hay cabezas, selector ni destilación con física |
| A2 | **Apoyada** (Zhang, Ding, Li, Padidar): la física en la salida final da la precisión; el margen aleja del borde |
| A3 | Sin evidencia nueva |
| A4 | **Apoyada, y debería pasar delante de A5.** Los requisitos relajados alejan los datos del borde; las fronteras nuevas atacan la brecha |
| A5 | **Cuestionada como prioridad, no descartada.** La variante generativa, aplazada; las cabezas, detrás de E1 |
| A6 | Neutral. Zonas por cabeza serían una forma de plantilla (Li) |
| A7 | Neutral. E1(b) dice de paso si los vecinos dan buenas familias |
| A8 | Apoyada solo como híbrido: refinar mejora los candidatos (Li, §V.E; Zhang, Tabla 1) |
