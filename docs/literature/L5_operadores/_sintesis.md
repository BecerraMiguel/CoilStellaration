# L5 — Operadores neuronales: síntesis

Fichas: `huang2024` (la decisiva), `li2021`, `li2023`, `tran2023`, `bartolucci2023`, `wen2026`, `dehoop2022`. Lo marcado «medido» es cálculo nuestro con NumPy sobre train y val propios, nunca test
(scripts en `data/literature/L5_operadores/`, solo en local). Lo demás lleva su cita.

## Respuesta corta

1. **Una FNO no es la primera cosa que hay que probar en un modelo puro.** Como codificador de la frontera (sitio a) puede ayudar, pero la evidencia es indirecta. Como potencial de corriente (b) o como cabeza
   auxiliar de B·n (c), no hay evidencia que la respalde y hay argumentos en contra.
2. **Lo que sí parece importar es la representación de la entrada**, y eso se puede probar antes sin FNO.
3. **Hallazgo propio: la entrada no está canonicalizada en el sentido de θ.** El 35 % de las fronteras fixed de train recorren la sección al revés que el resto. Afecta a la mezcla de fronteras de la receta, y
   la receta puntúa mucho peor en ese grupo. Arreglarlo no cuesta nada y va antes que cualquier FNO (E0).

## 1. ¿Aporta una FNO en un modelo puro?

### El argumento duro: el MLP ya lo tiene todo
La frontera son 81 números que varían (45 + 45 menos los fijos; con los 4 requisitos, 85 entradas). La síntesis coeficientes → (R, Z) en malla es **lineal**: la primera capa de un MLP puede hacerla. Una FNO no añade información; añade un sesgo:
pesos compartidos entre puntos, funciones geométricas no lineales ya calculadas (normal, área) y localidad para que cada bobina lea su zona. Eso solo vale si el límite es el aprendizaje, no la información ni la pérdida.

**A favor de que la representación importe:**
- Con entrada lineal en 20 coeficientes y 10⁴ datos, la red con entrada en forma de función tiene ~3 veces menos error que la densa (`huang2024operator`, fig. 5b, leído del gráfico). Con un perfil de 7 parámetros, ~2 veces
  menos (fig. 8). No igualan parámetros.
- Los autores sospechan que parte de la brecha viene de dar los coeficientes blanqueados. Nuestra receta los estandariza uno a uno, que es casi lo mismo.
- Tenemos 53,000 filas pero solo 5,808 fronteras distintas en nuestro train: pocas en el eje que la FNO codifica.

**En contra:**
- Con un espacio de formas de 2 parámetros, dar parámetros o geometría fue igual (`shukla2023deep`, tabla 3).
- La FNO destaca con entradas rugosas; con entradas suaves hay métodos mejores (`westermann2026performance`, resumen). Las nuestras son suaves.
- Su ventaja publicada es sobre todo al predecir **campos** (`dehoop2022cost`, §4.3). Nuestra salida es un vector.

### Sitio por sitio

| Sitio | ¿Encaja? | Veredicto |
|---|---|---|
| (a) Codificador en malla + lectura por atención cruzada | Sí: función periódica en 2D, malla estructurada; no hace falta Geo-FNO ni SFNO | **Probar, después de E0 y E1** |
| (b) Potencial de corriente → bobinas | El mapa superficie a superficie encaja; pasar de potencial a bobinas exige cortar contornos. REGCOIL resuelve ese potencial con mínimos cuadrados regularizados (`landreman2017improved`): ponerlo en el grafo sería optimizar en inferencia | **No.** El arranque REGCOIL da S ≤ 0.12 en nuestras pruebas; como etapa intermedia arrastra ese error |
| (c) Cabeza auxiliar de B·n en entrenamiento | La pérdida ya calcula B·n exacto y su gradiente llega a toda la red. La cabeza solo aprende a predecir el propio error | **Baja prioridad.** Solo tiene sentido si esa predicción alimenta una corrección (diseño P3) |
| (d1) La malla como preproceso de un MLP | Da las funciones no lineales sin capa espectral | **Probar: es el control de (a)** (E1) |
| (d2) FNO 1D sobre cada bobina | Con 15 modos, la convolución espectral es una matriz por modo | No |
| (d3) DeepONet (frontera → rama, t → tronco) | Equivale a predecir coeficientes en una base aprendida | No |

### Qué dice el espectro del error que hay que bajar (medido, 60 instancias sanas de val, malla 64 × 64 por periodo)

Fracción mediana de la energía de B·n/|B| fuera de cada corte (|m|, |n| ≤ M):

| | M = 4 | M = 6 | M = 8 | M = 12 | Máx/RMS |
|---|---|---|---|---|---|
| Referencia DESC | 90 % | 50 % | 23 % | 4 % | 5.3 |
| Nuestra receta (seed 0) | **33 %** | 11 % | **6 %** | 0.8 % | 3.3 |

Comprobación: ε_max de la referencia sale a 0.983 del objetivo (mediana); la malla de 64 se salta un poco el máximo.
- **El error de nuestra red es suave**: dos tercios están en |m|, |n| ≤ 4. No es el rizado de alta frecuencia que dejan las bobinas discretas (lo que domina en la referencia). Es un desajuste global de posición o forma.
- Eso hace plausible que una red lo corrija con pocos modos, y resta peso a la idea de que faltan armónicos altos en la salida.
- Mide energía, no el máximo; y es una sola seed y 60 casos.

### La entrada no es canónica en θ (medido, fixed, train)
- θ → −θ deja **la misma superficie** con otros coeficientes: r_cos[m, n] → r_cos[m, −n] y z_sin[m, n] → −z_sin[m, −n] para m ≥ 1. El 35.3 % de las 5,808 fronteras tienen z_sin[1, 0] > 0 y el resto < 0. En N_FP = 2, 4 y 5, el 2–4 %.
- Girar θ en las minoritarias baja la distancia a su vecina mayoritaria más cercana de 0.306 a 0.105 (dentro de la mayoría es 0.029). Así que **siguen siendo, en parte, otra familia**: menor relación de aspecto y otra triangularidad.
- **La receta puntúa peor ahí** (3 seeds, val-full, 2,299 sanos): S 0.508 frente a 0.645. En tight, strict **0 de 210** frente a 9.0 %; en medium 16.5 % frente a 33.5 %; en loose 80 % frente a 93 %. IC 95 % de la diferencia
  global, por bootstrap de fronteras: S [−0.21, −0.07]; strict [−11.8, +1.4] puntos. No demuestra la causa: el grupo puede ser más difícil y tiene menos datos.
- **La mezcla de fronteras sí se estropea.** El 47 % de los pares mezclados junta sentidos opuestos, y el 40 % de esas mezclas tiene secciones que se cruzan a sí mismas (1.4 % si el sentido coincide; 0 % en las reales).
  Son ~19 % de las filas mezcladas, un ~10 % de cada batch, con un plasma imposible. Mirado en 3 planos, así que es un mínimo.

## 2. Modos, malla y aliasing
- **R y Z** tienen banda exacta 4: cualquier malla de más de 8 puntos por eje las representa. El problema son las funciones no lineales (tabla en `bartolucci2023_aliasing.md`).
- **Usar normal y área; no usar curvaturas crudas**: en 32 × 32 su error de muestreo es del 43 % (H) y 63 % (K).
- **Receta:** calcular en 64 × 64 por periodo, filtrar a |m|, |n| ≤ 8 y bajar a 32 × 32. Todo con matrices fijas.
- **Modos del codificador:** 8 por eje. La guía práctica pide no pasar de la mitad de la resolución (`duruisseaux2025fourier`, §3.4 y §4.2); 8 de 16 deja margen para la activación. Las no linealidades regeneran modos altos (`li2021fourier`, §5.5).
- **Modos de un corrector:** 8 bastan para el error actual (94 % de la energía), pero con 8 se pierde el 23 % de la energía que deja una referencia. Para acabar el trabajo hacen falta 12 o más, en malla ≥ 32 × 32.
- El aliasing interno rompe la equivarianza y el cambio de malla; a **malla fija** no hay prueba de que empeore la precisión. Basta un test de desplazamiento.
- **Sesgo espectral.** `rahaman2019spectral` habla de frecuencias de la función entrada → salida, no del armónico k de una bobina. `ainslie2026dynamics` (resumen e introducción) matiza que en operadores el sesgo lo fijan los autovalores del
  núcleo de entrenamiento, y que en redes densas el error es casi plano por modo. Ninguno justifica una FNO aquí; sí apoyan mirar el acondicionamiento de entradas y salidas.

## 3. FNO, Transolver, DeepONet y MLP a igualdad de parámetros
**No hay una comparación publicada que cubra nuestro caso** (salida vectorial, 50,000–150,000 filas, MLP residual fuerte, mismos parámetros). Lo más cercano:

| | Evidencia | Datos | Límite para nosotros |
|---|---|---|---|
| FNO vs. MLP sobre coeficientes (PCA-Net) | FNO con menor error y menos parámetros (`dehoop2022cost`) | ≤ 20,000 | Salida = campo; MLP simple |
| FNO con salida vectorial vs. MLP | ~2–3 veces menos error con 7–20 parámetros (`huang2024operator`) | ≤ 10,000 | Sin igualar parámetros; regresión |
| FNO vs. DeepONet | Parecidos en la mayoría de 16 problemas; FNO más sensible al ruido (`lu2022comprehensive`) | – | Campos |
| Transolver vs. FNO | 2–4 veces menos error en geometrías (`wu2024transolver`, tabla 2) | ~1,000 | Campos |
| Atención dentro de Transolver | Prescindible: −2.6 % a +7.9 % (`wen2026transolver`) | – | Lo esencial es el acoplamiento global repetido |
| FNO como interpolador de funciones de pocas variables | Iguala o supera a MLP y KAN (`niarchos2026neural`) | – | Funciones analíticas; taller |

En fusión: hay FNO para evolución de plasma (`gopakumar2023plasma`, solo resumen). En arXiv no encontramos ninguna para bobinas de stellarator ni para B·n.

## 4. Exportación, parámetros y simetrías
- **DFT como matrices fijas, recomendado.** Medido en onnxruntime 1.32 (CPU, 1 hilo; 32 × 32 × 64, 8 modos, una dimensión): mismo error frente a NumPy (2 × 10⁻⁷), 1.4 ms frente a 3.9 ms del operador `DFT`, y 4.6 kB de constantes.
  El operador existe desde el opset 17; con opset 20, el nuestro, corre en CPU. La tabla de núcleos de onnxruntime no lista `DFT` para CUDA.
- **Pesos espectrales (números reales, 64 canales, 8 modos):** densa 2D, 1.25 M por capa; factorizada con su MLP puntual, 0.16 M por capa.
- **50 MiB en float32 son ~13 M de parámetros**: todos los diseños caben.
- **Periodicidad:** exacta con ζ = N_FP·φ. En `variable_shape`, N_FP entra como condición.
- **Simetría de stellarator**, (θ, ζ) → (−θ, −ζ): separar canales pares (R, área) e impares (Z). En un núcleo lineal, par → par pide coeficientes reales e impar → par imaginarios: mitad de pesos. Las activaciones sobre canales impares
  deben ser impares (por ejemplo, compuerta par × impar). Para la primera prueba, no merece la pena.
- **Evaluar la frontera en el grafo no rompe la pureza**: es geometría de la entrada. No evalúa Biot–Savart ni optimiza.

## Diseños propuestos
Entrada común: frontera con θ canonicalizado, 64 × 64 → filtro a 8 modos → 32 × 32; canales R − R₀, Z, normal (3), área, cos/sin de θ y ζ (4) y log de los 4 requisitos. Salida: 5 × (45 + 1), normalizada como ahora. Parámetros calculados por nosotros.

**P1 (puro). Codificador F-FNO y decodificador de bobinas — ~7.4 M.** F-FNO de 4 capas, 64 canales, 8 modos por eje (0.66 M) → proyección a 320 → 16 × 16 tokens. Cinco consultas de bobina (embebido del índice + requisitos). Cuatro bloques de
auto-atención entre bobinas, atención cruzada a la frontera y FFN ×4, con d = 320 y 8 cabezas (6.55 M). Cabeza por bobina de 2 capas. La lectura repetida en cada bloque sigue el aviso de `wen2026transolver`.

**P2 (puro). ResMLP con una rama F-FNO — ~7.3 M.** La misma F-FNO (0.66 M) se resume con un funcional en 45 modos bajos a 256 números (1.47 M), que se concatenan a las 85 entradas actuales. ResMLP 768 × 4 (5.2 M, frente a 7.34 M de la actual).
Es el cambio más pequeño: conserva la receta que funciona y aísla la rama. **Es el que probaría primero.**

**P3 (puro según nuestra definición, pero en zona gris). Corrector con error aprendido — ~10 M.** ResMLP 768 × 4 → bobinas c₀; una F-FNO predice el mapa de B·n de c₀ en |m|, |n| ≤ 8, supervisada con el mapa exacto **solo al entrenar**; otro bloque
lee ese mapa y corrige. En inferencia no hay física explícita, pero sí un Biot–Savart aprendido: hay que declararlo. **Pega:** para operadores de frontera aprendidos a ciegas, la FNO da un 4–5 % de error relativo, y 0.3–1.5 % con la parte
principal analítica (`ling2026principal`, tablas 1 y 3). Nuestros objetivos de ε son del 0.3–1.25 %. Serviría para quitar el error grueso, no para cumplir tight.

**H (híbrido, Track B). Red base + 2–3 rondas con Biot–Savart exacto — ~9.5 M.** Base actual; en cada ronda, B·n exacto en 32 × 32 → F-FNO de 12 modos (0.9 M) → atención cruzada por bobina → corrección. Pesos compartidos entre rondas. Es donde
la FNO encaja mejor, pero los optimizadores en el grafo ya llegan a ~100 %: solo aportaría menos pasos. Variante a comparar: dar a la red el gradiente de la pérdida de campo respecto a los coeficientes (Jᵀr), sin FNO.

## Ventajas y desventajas

| | FNO como codificador | ResMLP actual |
|---|---|---|
| Información | La misma | La misma |
| Sesgo | Pesos compartidos en el toro, localidad | Ninguno |
| Funciones geométricas | Dadas (normal, área) | Debe aprenderlas |
| Cómputo por paso | Mayor: ~+50 % por seed (estimación, sin medir) | 45 ms por paso |
| Complejidad | Malla, filtro, aliasing, lector | Mínima |
| Evidencia en este benchmark | Ninguna | 32.3 % strict en sanos |

## El mejor caso en contra
La pérdida es física y exacta, la red tiene 7.3 M de parámetros para 85 entradas suaves, y los fallos coinciden entre seeds y entre modelos públicos distintos. Si el límite es la multimodalidad (A5), la dificultad propia de ciertas instancias o la
optimización de un máximo, un codificador mejor deja el mismo resultado con más coste. Además, todas las victorias publicadas de la FNO son en regresión de campos. Nuestro dato del error suave es ambiguo: es lo que se vería con una mala
representación, pero también con una red que promedia soluciones.

## Experimentos propuestos para la Fase 5
Control común: receta D-026/D-027, 3 seeds, `val-full`, strict y S en sanos, por estrato **y por sentido de θ**. Coste en T4.

**E0. Canonicalizar θ (no es una FNO; va primero).** Hipótesis: parte de los fallos viene de mezclar dos convenios. Cambio: si z_sin[1, 0] > 0, aplicar θ → −θ a la entrada, antes de estandarizar y **antes de mezclar**. Las bobinas no cambian. Control: la
receta actual (ya entrenada), con los mismos parámetros. Coste: 3 × 75 min. Abandono: si S en sanos del grupo minoritario sube menos de 0.03 y el strict total no mejora. Aun así conviene dejarlo, porque corrige las mezclas imposibles.
*Aparte:* un test de que la superficie, d_CP y ε no cambian con la transformación.

**E1. Representación sin FNO.** Hipótesis: límite de representación. Cambio sobre E0, con la misma ResMLP y anchura ajustada a 7.3 M: (a) coeficientes con una escala común por orden max(|m|, |n|); (b) añadir los modos ≤ 8 de normal y área. Control: E0.
Coste: 2 × 3 × 75 min. Abandono: las dos variantes dentro de ±3 puntos de strict y ±0.02 de S.

**E2. P2 frente a su control sin rama espectral.** Solo si E1(b) mejora. Hipótesis: la mezcla global en el toro aporta más que dar los canales. Control: la misma P2 cambiando la convolución espectral por la media global de la malla, con el MLP puntual
ensanchado a iguales parámetros. Coste: 2 × 3 × ~110 min (estimado). Abandono: diferencia < 3 puntos de strict. P1 solo si P2 gana.

**E3. Corrector con error aprendido (P3).** Hipótesis: el 67 % del error, en modos bajos, se puede predecir y quitar en el mismo pase. Antes de entrenarlo entero, una prueba barata: congelar la receta, entrenar solo la F-FNO que predice B·n de sus
bobinas, 1 seed, < 60 min. Seguir solo si explica > 80 % de la varianza del mapa en fronteras de val no vistas. Completo: 3 × ~120 min, con control ResMLP de 10 M. Abandono: < 3 puntos sobre ese control.

## Apuestas
- **A3 (canonicalizar, descartada): reabrirla para la frontera.** Se descartó para el origen de t de las bobinas; el sentido de θ de la entrada es otra cosa.
- **A4:** apoyada con una condición: las mezclas de fronteras deben juntar el mismo sentido de θ.
- **A5:** ni apoyada ni cuestionada. El error suave es compatible con promediar soluciones.
- **A6:** apoyo débil (representar mejor; `ling2026principal` gana mucho al quitar la parte analítica y aprender el residuo).
- **A8:** la FNO encaja mejor aquí, pero es Track B.
- **A1, A2, A7:** sin cambios.

## Nota del coordinador (tras el diagnóstico E6)
E6 mide strict 66 % en fronteras de entrenamiento y 32 % en nuevas: el límite es la generalización. Para la FNO cambia una cosa. Su sesgo (pesos compartidos sobre el toro) pasa a tener un motivo más claro, porque son pocas fronteras
distintas (5,808). Sigue siendo una hipótesis: los trabajos leídos con pocos datos no igualan parámetros ni usan pérdida física. Se mantiene el orden E0 → E1 → E2. La orientación de θ se comprobó de forma independiente
(`scripts/fase3/diagnostics_summary.py`, `orientation`): 35.3 % de las fronteras, 24 % de mezclas que se cruzan y 6 % tras unificar el sentido.
