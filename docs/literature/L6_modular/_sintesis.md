# L6 — Módulos especializados por requisito, todos activos

Pregunta: ¿conviene repartir campo, d_CC, d_CP y curvatura entre módulos que actúan siempre, en lugar de una red única con los mismos parámetros?

## 1. Respuesta corta

1. **No hemos encontrado evidencia que respalde la idea para nuestro caso** (una salida común, cuatro requisitos, muchas instancias). La evidencia cercana es mixta, y
   lo que más pesa en ella es **cómo se ponderan las pérdidas**, no tener módulos.
2. **En nuestros fallos casi no se ve conflicto entre requisitos.** En el 80 % de las instancias que solo fallan ε, la red cumple la geometría con holgura y las
   penalizaciones geométricas están apagadas (§2). Un módulo geométrico más respetuoso con el campo no tiene nada que corregir ahí.
3. **Recomendación: un diagnóstico barato antes de construir nada** (E0). Si lo supera, la forma a probar es la cadena campo → geometría con penalización
   **unilateral**, no las cabezas aditivas ni un espacio nulo estricto.
4. La idea conserva valor por **interpretabilidad**, siempre que no baje la nota. Su versión fuerte necesita medir el campo en inferencia y es Track B.

## 2. ¿Dónde está el conflicto? Medida propia

Datos: predicciones ya guardadas de la receta con D-026/D-027 en `val-full`, 2,299 objetivos sanos × 3 seeds. Solo lectura de resultados. «Apagada» = la métrica cumple el
margen con el que empieza a penalizar el entrenamiento (d_CC ≥ 1.04, d_CP ≥ 1.03, κ ≤ 0.985 veces el objetivo).

| Medida (media de 3 seeds; rango) | Valor |
|---|---|
| Fallos en los que ε incumple / es lo único que incumple | 97.8 % / 68.5 % (en test: 97 % / 60–65 %) |
| Tres penalizaciones geométricas apagadas, si solo falla ε | **80.2 %** (78.3–82.0) |
| Ídem, en cualquier fallo de ε | 56.2 % (52.0–59.5) |
| Incumple geometría, si ε falla / si ε se cumple | 30.0 % / 4.6 % |
| Cumplen ε (con o sin geometría) | 32.7 % |
| Holgura mediana si solo falla ε: d_CC, d_CP, κ sobre su objetivo | 1.16, 1.11, 0.58 |
| Misma instancia, 3 seeds: correlación de rangos de ε con d_CC, d_CP, κ | 0.00, 0.09, 0.02 |
| Dispersión de ln ε entre instancias / entre seeds de una instancia | 0.71 / 0.10 |

La receta fiel da lo mismo (81.0 % y 51.6 % apagadas; correlaciones entre −0.03 y 0.04).

Lectura (inferencia nuestra):
- **No hay intercambio visible.** Si hubiera que pagar ε con geometría, la seed con menor ε tendría peor geometría. No ocurre.
- Los fallos geométricos acompañan a los de campo. Parecen instancias difíciles, no un requisito ganando a otro.
- El conflicto posible está **en los pesos y entre instancias**: la geometría de unas filas contra el campo de otras. `elich2023paradigms` (§4.2) mide en visión que el choque
  entre ejemplos es comparable al choque entre tareas.
- Hay un acoplamiento de magnitud en nuestra pérdida, `log1p(campo + 300·geometría + ancla)`: si una fila viola la geometría, el denominador común
  **reduce también su gradiente de campo**. Solo afecta a las filas con geometría activa (44 % de los fallos de ε) y se arregla con una línea (E1).

Límites: es una foto del modelo final. Que la penalización esté apagada no prueba que la geometría no influya: bajar ε a la mitad podría exigir acercarse a algún límite, y los casos
que solo fallan ε tienen menos holgura en d_CP que los aciertos (1.11 frente a 1.24). Por eso hace falta E0.

## 3. Qué dice la literatura

**¿Supera la especialización a una red única con los mismos parámetros?**

| Evidencia | A favor | En contra o condición |
|---|---|---|
| `mittal2022modular` | Especialización perfecta gana en el 61 % de los experimentos | La aprendida gana por poco; con pocas reglas, la red única iguala o mejora. Reparte ejemplos, no requisitos |
| `bena2021dynamics` | Aparece con entradas separadas y recursos escasos | Separar la estructura no garantiza separar la función |
| `kim2026adapters` | Helmholtz: 3e-4 frente a 1.2e-2 de una red ancha igual de grande | En Helmholtz los adaptadores solos dan 1.3e-2, pero son los mejores en convección–difusión y Allen–Cahn. Falta la red ancha con reponderación |
| `wang2023multistage`, `howard2023stacked` | Etapas mejores que una red única con los mismos o menos parámetros | Funciones de 1–2 variables, sin ruido; reparten escala, no requisitos |
| `frikel2023proximal` | Garantía de no estropear los datos | Espacio nulo estricto: error 21 veces el de la red libre |
| `fiaschi2024lexicographic` | Prioridades por proyección, con menos parámetros y nota similar o mejor | Clasificación jerárquica; cabezas separadas |

**Cuándo sí:** subtareas separables, muchas, con entradas propias, o un residuo medible en cada etapa. **Cuándo no:** pocas, con entrada y salida comunes y límite de
generalización. Nuestro caso se parece más al segundo.

**Cirugía de gradientes** (`yu2020gradient`, `liu2021cagrad`, `navon2022bargaining`, `liu2024config`; de CAGrad y Nash-MTL solo se leyó el resumen). Con pesos bien ajustados, la suma
iguala a estos métodos en visión, traducción y robótica (`kurin2022defense`, `xin2022current`, `royer2023scalarization`). Dos matices: en redes lineales con poca capacidad
la suma no alcanza todo el frente (`hu2023revisiting`), y en redes físicas ConFIG y PCGrad sí mejoran a Adam según sus autores, aunque `kim2026adapters` obtiene lo contrario en parte de los casos.
Además, AdamW rompe la garantía (`xiao2026mismatch`), y `wang2025alignment` (leído hasta §3) atribuye el alivio al precondicionado de segundo orden: es una pregunta de optimizador.

**MoE como contraste.** MMoE (`ma2018mmoe`, solo resumen) y soft-MoE (`puigcerver2023soft`, solo resumen) mezclan expertos con pesos que dependen de la entrada o de la tarea. Con una
única salida y los cuatro requisitos siempre presentes, MMoE se reduce a una mezcla sin tarea que elegir. El catálogo de `pfeiffer2023modular` (leídas §4.2.1 y los resúmenes) ve el
enrutado aprendido a menudo peor que el fijo, por inestabilidad y colapso. El nuestro sería fijo: ese riesgo desaparece, pero no el de que un módulo haga el trabajo de otro.

## 4. Las cuatro formas

**Sumar sobre los mismos 230 coeficientes.** Con c = c₀ + Σ Δ_k, sumar una función cualquiera a Δ₁ y restarla de Δ₂ deja igual la salida y la pérdida final. Esa pérdida no identifica a los
módulos: «Δκ» puede arreglar el campo. Si las cabezas son lineales, c = (ΣW_k)·h es **una sola capa lineal**. Con SGD y cada pérdida en su cabeza, el paso de ΣW_k es el de la red única
para esa capa; con Adam cambia solo la normalización por pérdida, es decir, una reponderación.

| Forma | Ventajas | Desventajas | Veredicto |
|---|---|---|---|
| (a) Tronco + 4 cabezas aditivas | Muy simple; atribución inmediata | No identificable; lineal equivale a la red única; cada cabeza ignora lo que hacen las otras | Descartar, salvo como demostración |
| (b) Cadena con prioridad, campo primero | Papeles claros con stop-gradient; salidas intermedias medibles | El segundo módulo puede deshacer al primero; sin física no ve el error real | Solo como escalón hacia (c) |
| (c) Cadena + penalización de campo al entrenar | Evita que geometría estropee el campo; mide la fuga | La simétrica prohíbe también mejorar ε; sin garantía en instancias nuevas | **La mejor de las modulares**, en versión unilateral |
| (d) Red única, con y sin cirugía | Sin supuestos; capacidad compartida | No explica nada | **Control obligatorio** y opción por defecto |

**¿JVP?** No hace falta. Con el campo calculado en c₁ y c₂, la diferencia r(c₂) − r(c₁), con r = B·n/|B|, es el cambio exacto y no cuesta más. J·Δgeo es su aproximación lineal. El JVP solo
interesa como diagnóstico local.

**Track B (aparte).** Evaluar Biot–Savart dentro del grafo y repetir rondas da a cada módulo el error **real** de su instancia: la información que falta en (a)–(c). Es refinamiento
desenrollado (A8), híbrido. El informe de la Fase 2 cita envíos con una segunda red que lee el error de campo y sube hasta el 78.6 % de strict. Ese salto habla de la información, no de la modularidad.

**Cómo garantizar que un módulo haga su trabajo**
1. Pérdida propia **y** stop-gradient en su entrada. Solo con la pérdida final no hay identificación.
2. Salida intermedia con significado (c₁ es un coilset evaluable), no un sumando suelto.
3. Última capa a cero y salida a escala de corrección: al empezar c₂ = c₁ = c₀.
4. Prueba de función por ablation en validación: sin el módulo geométrico deben subir los fallos geométricos y ε cambiar poco.
5. `schug2023modular` (solo resumen) demuestra identificación de módulos en un marco profesor–alumno si los datos cubren suficientes combinaciones. No cubre nuestro caso.

**Interpretabilidad que se gana:** saber qué cambia cada módulo en cada métrica, qué requisito cae al apagarlo y cuánto campo toca la geometría. Es funcional: no explica el
cálculo interno. En (a) ni eso es fiable. Con la red única ya se obtiene algo parecido mediante el gradiente de cada métrica respecto a la salida.

## 5. El mejor caso en contra

1. **No hay información nueva.** Sin física en el grafo, c₀ es función de la entrada; el segundo módulo recibe lo que el tronco ya sabía. La cadena es más profundidad con pérdidas intermedias. «Corregir» significa predecir el
   error típico, no el de esa instancia.
2. **El requisito dominante no tiene rival.** ε es lo único que falla en el 60–69 % de los fallos, y en el 80 % de esos casos la geometría ya no empuja. La modularidad reparte un trabajo que en esencia es uno.
3. **El espacio nulo protege lo que está mal.** Conservar el campo del primer módulo sirve si ese campo es bueno; aquí supera el objetivo en un 85–91 % de mediana.
4. **Cuesta capacidad y cómputo.** Con los mismos parámetros, el tronco pierde capas y cada módulo ve menos. Las pérdidas intermedias añaden evaluaciones de Biot–Savart. Ese
   tiempo compite con más pasos, más ancho o promediar redes, aún sin probar.
5. **El límite parece la generalización.** Sin mezclar fronteras, la pérdida de entrenamiento siguió bajando y strict no. Ningún trabajo de conflicto de gradientes ataca eso.

Qué cambiaría esta opinión: que al quitar la geometría ε mejorase mucho (E0), o un choque de gradientes claramente mayor que el que hay entre ejemplos.

## 6. Diseño recomendado, si E0 lo justifica

**Grafo** (ancho 732; ~7.36 M de parámetros, +0.2 % sobre los 7.34 M actuales; ~28 MiB en ONNX):
- Tronco: entrada 85 → 732 y **4 bloques** residuales como los actuales. Cabeza base → c₀ (230 coeficientes normalizados).
- Módulo de campo: h + E₁(c₀), con E₁ lineal 230 → 732; **1 bloque**; salida 230 a cero. c₁ = c₀ + Δcampo.
- Módulo geométrico: h + E₂(c₁); **1 bloque**; salida a cero. c₂ = c₁ + Δgeo. Δgeo **no** toca las corrientes. Un solo módulo para d_CC, d_CP y κ, con tres métricas registradas: separar en
  tres solo tendría sentido si chocasen entre sí, y no hay indicio. Cada módulo suma ~1.4 M.

**Pérdidas** (F = campo, G = geometría, A = ancla; sg = stop-gradient):
- Tronco y base: L_fin = log1p(F(c₂) + 300·G(c₂) + 0.02·A(c₂)), como ahora, a través de los módulos con sus pesos congelados.
- Campo: log1p(F(c₁)), con sg en h y c₀.
- Geometría: log1p(300·G(c₂)) + λ·Σ relu(|r(c₂)| − max(sg|r(c₁)|, 0.85·ε_obj))²/ε_obj², con sg en h y c₁.

**Calendario:** 3,000 pasos de MSE solo sobre c₀; 100,000 de física con el one-cycle, batch 96, 50 % de mezcla y EMA actuales; λ de 0 a su valor en los primeros 10,000.
Elegir λ ∈ {1, 10} con 20,000 pasos y 1 seed. Coste estimado por seed: 1.3–2 veces la receta, por la segunda evaluación del campo (sin medir).

## 7. Experimentos propuestos

Métrica principal: strict y % que cumple ε en **objetivos sanos** de `val-full`, con bootstrap de fronteras y seeds. Umbral: 3 puntos con 3 seeds.

**E0. ¿Hay conflicto que resolver? (puerta; ~1.2 seeds × 75 min)**
- Hipótesis: la geometría impide bajar ε.
- Cambio: (i) `mu: 0` en la receta, 1 seed: **techo** del campo sin geometría; (ii) perfil de gradientes en los pasos 20,000 y 60,000 (coseno y normas campo–geometría, con control entre mitades del batch).
- Control: receta actual, 32.7 % cumple ε.
- Abandono: si con `mu: 0` el % que cumple ε sube **menos de 5 puntos**, ninguna forma de evitar el conflicto puede ganar más que eso. Se cierra la línea modular como mejora de nota. Subir mucho no la confirma: sin
  restricciones el problema es más fácil.

**E1. Reponderar antes que modular (2–3 pilotos de 1 seed + 3 seeds del mejor; 5–6 × 75 min)**
- Hipótesis: lo que haya de conflicto es de magnitud.
- Cambio: log1p(F) + log1p(300·G) en lugar del logaritmo común; y `mu` ∈ {100, 1000}. Sin parámetros nuevos.
- Abandono: ninguna variante supera en 3 puntos a la receta. El mejor resultado pasa a ser el control de E2.

**E2. Cadena con prioridad (solo si E0 pasa; 6–9 seeds × ~75–150 min)**
- Hipótesis: con papeles separados se conserva el campo y se cumple la geometría.
- Brazos: cadena sin penalización, cadena unilateral, y el **mismo grafo con solo la pérdida final**. Red única 768×6 con la mejor pérdida de E1. Si el perfil muestra choque, una red única con
  cirugía de dos grupos aplicada tras Adam (+3 seeds).
- Medir también: fuga de campo, métricas en c₀, c₁ y c₂, y ablation de cada módulo.
- Abandono: no supera en 3 puntos al mismo grafo sin pérdidas por módulo. Si empata, queda como opción interpretable, sin decir que mejora.

**E3. Segunda etapa sin requisitos (3 + 3 seeds × ~40–75 min; independiente de E0)**
- Hipótesis: lo que ayuda es corregir a escala pequeña, no repartir requisitos.
- Cambio: congelar la receta y entrenar una corrección de ~1.4 M con la pérdida completa. Control: continuar la receta el mismo tiempo con el calendario reiniciado, y la misma red desde cero con esos parámetros de más.
- Abandono: no supera al control en 3 puntos.

Orden: E0 → E1 → (E2). E3 encaja mejor junto a las pruebas de «entrenar más».

## 8. Apuestas A1–A8

- **A1:** la hace posible; el perfil de gradientes la reutiliza.
- **A2:** apoyada. Cuestionados el peso 300 y el logaritmo común, heredados y sin barrer que sepamos.
- **A3:** sin relación.
- **A4:** apoyo indirecto: si el límite es generalizar, más datos por física atacan la causa.
- **A5:** sin evidencia directa en estas fichas. Que las seeds fallen en lo mismo no distingue multimodalidad de falta de precisión.
- **A6:** apoyo parcial (`wang2023multistage`): residuos escalados e inicializados a cero, en problemas mucho más sencillos.
- **A7:** sin relación.
- **A8:** reforzada como **híbrido**: medir el error en inferencia es lo que daría trabajo real a los módulos.
- **Nueva (módulos por requisito):** cuestionada como mejora de nota; condicionada a E0. Interés propio por interpretabilidad.

## 9. Sin verificar
- No hay medida de gradientes en los pesos, ni de strict en filas de entrenamiento con la receta final. Las dos hacen falta para separar optimización de generalización.
- Los costes de E2 y los del perfil son estimaciones.
- Los scripts del §2 están en `data/literature/L6_modular/` (local, sin versionar).

## Nota del coordinador (tras E3 y la revisión en frío)
Dos resultados posteriores suavizan el veredicto de esta síntesis. E3 encuentra conflicto en los pesos entre el campo y d_CP (coseno −0.19, negativo en 19 de 20 batches), por encima del criterio fijado. Y el 80 % de «penalizaciones apagadas» está
condicionado a que solo falle ε: en todos los fallos de ε es el 56 %, y en los aciertos el 96 %. La cadena unilateral se prueba en la Fase 5 sin puerta previa (X9 de `03_literature_review.md`).
