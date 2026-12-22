# L7 — Geometría, conjuntos y simetrías

Pregunta: ¿ayudaría a **generalizar** (5,808 fronteras distintas en el entrenamiento de `fixed_shape`) un decodificador por bobina con atención, o un marco canónico, frente a la ResMLP plana de 7.3 M?

## 1. Respuesta corta

1. **No hay evidencia que respalde cambiar de arquitectura para generalizar mejor.** Los papers leídos muestran ventajas del sesgo estructural en regímenes de decenas de miles a millones de ejemplos o con datos sintéticos
   ilimitados; ninguno cubre unos miles de entradas distintas en ~40 dimensiones efectivas ni precisión del 10⁻³.
2. **La ResMLP ya es «una consulta por bobina».** Su capa final (768 → 230) tiene un bloque de pesos propio por ranura sobre un tronco común, y toda capa densa puede calcular cualquier transformación **lineal** de los modos
   (por ejemplo, la sección transversal en el ángulo de cada ranura). La atención cambia el sesgo de aprendizaje, no la clase de funciones.
3. **Las simetrías exactas existen y las he verificado, pero no dan datos en distribución.** Medio periodo y reflexión Z producen copias con etiqueta exacta y objetivos exactamente factibles, que caen lejos de los datos.
   θ→−θ no cambia las bobinas y conviene canonicalizarla en la entrada. Lo demás (escala, SE(3)) no aplica.
4. **Recomendación:** (i) canonicalizar θ y probar rasgos de sección por ranura en la ResMLP (barato, E-S1); (ii) solo si E-S1 no empeora, un decodificador por consultas con los mismos parámetros (E-S2);
   (iii) el aumento simétrico solo como control negativo (E-S3). El único sitio con argumento estructural fuerte es `variable_shape` (E-S4).

## 2. Hechos de partida (no repetidos)

Medidos por el coordinador y por otros agentes, solo citados: E6, strict en sanos 66 % en entrenamiento frente a 32 % en validación (el límite es de generalización); el 35 % de las fronteras fixed recorre θ al revés y
θ→−θ es exacta (`r_cos[m,n]→r_cos[m,−n]`, `z_sin[m,n]→−z_sin[m,−n]`); medio periodo y reflexión Z son exactas pero sus copias caen lejos de los datos, y solo el 1 % de las fronteras de validación gana un vecino más cercano.

## 3. Simetrías exactas del problema

Convención: `R = Σ r_cos[m,n] cos(mθ − N n φ)`, `Z = Σ z_sin[m,n] sin(mθ − N n φ)`, n de −4 a 4. La simetría de stellarator está ya incorporada: por eso solo hay `r_cos` y `z_sin`.
**Verificación propia** (NumPy, Biot–Savart de 256 segmentos por bobina y malla 24×24 en un periodo, 3 instancias de entrenamiento; su ε medio coincide con el de DESC dentro del 2 %): ε máx. y medio idénticos a 10 cifras en las cuatro transformaciones marcadas «sí».
d_CC, d_CP y κ son invariantes por ser isometrías; no los recalculé.

| Transformación | Entrada | Bobinas | Exacta | Cerca de los datos | Utilidad |
|---|---|---|---|---|---|
| θ→−θ (gauge) | `(r[m,−n], −z[m,−n])` | sin cambio | sí | N_FP = 3 tiene 35 % de fronteras con área > 0; en 2, 4 y 5 solo 0.7–1.6 % | canonicalizar (no aumentar) |
| φ→φ+π/N_FP (medio periodo) | `(−1)ⁿ·(r, z)` | rotar −π/N, reflejar `(x,−y,−z)`, invertir parámetro, reordenar por φ; corriente igual | sí | no: C2ST 0.984–0.996; NN 7.6–9.1 frente a 4.3–5.4 | auxiliar dudosa |
| z→−z (espejo) | `(r, −z)`, con θ canonicalizada: `(r[m,−n], z[m,−n])` | `z→−z`, parámetro invertido, corrientes iguales | sí | no: C2ST 0.991–0.992; NN 13–61 | ninguna |
| Escala global | `r00` ≈ 0.9986 ± 0.002–0.005 | ×λ, corrientes ×λ | sí | ya está fijada (R = 1) | nula |
| Orden, orientación, signo de corriente | – | ya canónicos en el dataset | – | sí | resuelta |
| Origen y sentido de t por bobina | – | `r(s+δ)`, `r(−s)` con corriente cambiada | sí (salvo rejilla de 401 puntos) | – | ya tratada (D-026) |
| Rotación continua, SE(3), escala libre | – | – | no: el toro y φ = 0 la rompen | – | EGNN y marcos SE(3) no aplican |

Observaciones: (a) los signos de los modos impares están fijados por convención (`|media|/σ` de `r[1,−1]` = 1.71 en N_FP = 3), eso es lo que detecta el test de dos muestras; (b) tras medio periodo o espejo, el
centroide en z de **todas** las ranuras cambia de signo (de +0.03…+0.14 a −0.03…−0.14); (c) el estrato de área > 0 en N_FP = 3 es una familia distinta, no la imagen de θ→−θ de la otra: las imágenes de las
fronteras de área < 0 quedan tan lejos de esa familia como las originales (8.9 frente a 8.5 en distancia estandarizada); (d) en la fase física la pérdida no usa las bobinas de referencia, solo frontera y objetivos: una copia exacta
aporta solo una **frontera nueva con objetivo factible garantizado**, y eso la distingue de las fronteras mezcladas (cuyos objetivos pueden ser imposibles).

## 4. Qué ganaría un decodificador por bobina con atención

| Componente | Ganancia plausible | Por qué podría no darse |
|---|---|---|
| Una consulta por ranura (`i/N_C`, Fourier de φ_i) | comparte pesos entre ranuras y entre los 17 pares (N_FP, N_C) | en fixed hay una sola combinación y las ranuras tienen distribuciones distintas; ya hay pesos por ranura |
| Atención cruzada a tokens `(m,n)` | calcula la sección en φ_i con la fase `N n φ_i` | una capa densa ya lo calcula; se puede dar como rasgo fijo |
| Autoatención entre ranuras | coordina d_CC entre vecinas | la capa oculta de 768 ya ve todas las ranuras |
| Semillas (Set Transformer) | varias salidas coordinadas; base de A5 | Lee et al. 2019: el máximo simple gana en la tarea de máximo; sin ablación de datos |
| Invarianza a permutación (Deep Sets) | tamaño variable | **descarta** el orden canónico que ya tenemos |

**¿Con cuántos ejemplos compensa un sesgo estructural?** Ningún paper da un umbral transferible. Brehmer et al. 2025: el sesgo equivariante da más eficiencia con pocos datos, y el aumento con muchas épocas la iguala
(problema con datos sintéticos ilimitados y simetría uniforme). Gorishniy et al. 2021: sobre 11 datasets de 20 mil a 1.2 millones de filas, ResNet y MLP afinados son competitivos y FT-Transformer gana en la mayoría;
Grinsztajn et al. 2022 (solo abstract y §5.4): con ~10 mil muestras los árboles superan a las redes y la invarianza a rotación de rasgos perjudica («preservar la orientación de los datos»). Nuestro régimen, **5,808 fronteras (9 filas por frontera),
participación efectiva ~40 y 68 componentes para el 95 % de la varianza** (N_FP = 3, medido), queda por debajo de los regímenes estudiados. La respuesta honesta es: hay que medirlo.

## 5. Salida: ¿coeficientes, puntos, splines o marco local?

- **Puntos o splines:** un cambio lineal invertible de la base de salida lo absorbe la última capa lineal; cambia el condicionamiento (por eso el baseline del paper escala por `1.2^−q` y nosotros estandarizamos por
  coeficiente), no la clase de funciones. No encontré un estudio que compare Fourier, puntos y splines para curvas cerradas; no se sostiene un cambio.
- **Marco local por bobina** (centroide, normal y forma en el plano): es no lineal, sí cambia la geometría de la optimización, pero no hay evidencia a favor y la estandarización por coeficiente ya resta una plantilla por ranura.
- **No es un cuello de compresión:** por ranura bastan 32–38 de 45 componentes para el 99 % de la varianza y 165 de 225 en el conjunto; con tolerancias de 0.05–0.5 mm eso es poco margen para recortar.
- La holgura de gauge (origen de t, sentido) es una dirección nula de la pérdida física; solo importa en la fase de MSE (3,000 pasos).

## 6. El mejor caso en contra de cambiar de arquitectura

1. **El problema es de datos, no de forma.** E6 (66 % frente a 32 %) muestra que la red ajusta lo visto y no generaliza; un decodificador con más estructura sigue viendo 5,808 fronteras.
2. **La clase de funciones es la misma** para cualquier transformación lineal fija de la entrada o salida; los sesgos de atención solo modifican el camino de optimización.
3. **Las simetrías que habrían dado datos gratis están rotas por la convención del dataset.** Un aumento exacto produce puntos de otra distribución (C2ST ≥ 0.98), y en ModelNet40 aumentar redujo la exactitud de 78.1 a 62.4 %
   (Lawrence et al. 2026, Tabla 1) cuando el dato está así de canonicalizado; en QM9 ayudó. El resultado depende de la tarea.
4. **La evidencia externa favorece al MLP afinado en datos tabulares pequeños** y el FT-Transformer, que sí gana, cuesta más cómputo y tiene referencia en conjuntos ≥ 20 mil filas.
5. **Cada arquitectura nueva gasta ~75 min × 3 seeds** y, con 3 seeds, solo se ven diferencias de unos 3 puntos de strict.
6. Lo que sí merece probarse es barato y no cambia la arquitectura: canonicalización de θ y rasgos de sección.

## 7. Experimentos propuestos (Fase 5)

Todos sobre `fixed_shape`, receta actual, 100,000 pasos, métrica en **sanos de `val-full`**, además de estrato de θ (35 % frente a 65 %).

| ID | Hipótesis | Cambio exacto | Control | Coste | Abandono |
|---|---|---|---|---|---|
| **E-S1** | Parte del error de generalización viene de que el 35 % tiene θ al revés y de que la sección en φ_i hay que aprenderla | (a) canonicalizar θ en la entrada (voltear si el área al φ = 0 es > 0); (b) añadir a la entrada la sección `R, Z` en 12 puntos de θ para cada φ_i (transformación lineal fija; φ_i = media por ranura) | Receta actual, mismos pasos y parámetros (ajustar ancho) | 3 seeds × 75 min por brazo = 3.75 h el brazo (el control de 3 seeds ya existe) | < 1 punto de strict en sanos o empeora el estrato de θ normal |
| **E-S2** | Un decodificador de consultas con atención cruzada a 90 tokens de modos generaliza mejor con los mismos parámetros | 5 consultas (posición de ranura + Fourier de φ_i) → 2 capas de atención cruzada → cabezas por ranura; autoatención entre ranuras; sobre la entrada de E-S1 | ResMLP 768×6 de 7.3 M | 3 seeds × ~75–150 min (más lento) | < 3 puntos de strict en sanos con IC, o ≥ 2× el tiempo sin ganancia |
| **E-S3** | El aumento exacto (medio periodo, espejo) mejora o daña; predicción: daña o neutral | 15 % del batch con copias exactas en la fase de MSE y en la física | Receta actual | 1 seed piloto 75 min; 3 seeds si hay señal | strict sano baja ≥ 1 punto o no sube ≥ 3 |
| **E-S4** (condicional, `variable_shape`) | Compartir pesos entre las 17 combinaciones por consultas (`i/N_C`) ayuda donde no hay un solo (N_FP, N_C) | Decodificador de consultas con N_FP y N_C como rasgos frente a ResMLP plana con enmascarado | Misma capacidad | por determinar (la receta aún no está entrenada en variable) | no iguala la plana en sanos |

## 8. Encaje con nuestros resultados

- La plana queda a 5 puntos del mejor puro público en sanos (32.3 % frente a 37.4 %, informe de Fase 2, §4.3); el cuello es la generalización (E6) y ε en el 97 % de los fallos. Ningún paper de este bloque ataca ε ni la falta de fronteras.
- Los puros públicos fallan en las mismas instancias (63 % sin resolver); eso sugiere falta de información de la frontera, compatible con la hipótesis de datos (L3) más que con una limitación de forma.

## 9. No pude verificar

- Tancik et al. 2020 (rasgos de Fourier para entradas de baja dimensión) solo se cita a través de Brehmer; no se probó. Efecto real de la atención en este problema (no entrenado). El test de dos muestras usa un MLP de NumPy pequeño y 600 pasos; no es el clasificador del paper. DETR y EGNN solo leídos en abstract o por encima; Wang et al. 2022 es teoría de dinámica no estacionaria, no la usé más allá de ver que el sesgo del aumento se anula solo con simetría perfecta.
- d_CC, d_CP y κ bajo las transformaciones: por argumento de isometría, no recalculadas.

## 10. Apuestas A1–A8

- **A1, A2:** sin efecto. **A3:** distinta de esta canonicalización (origen de t, descartada); aquí la canonicalización de θ de la frontera es una apuesta nueva, apoyada por E6 y el 35 % medido por el coordinador.
- **A4:** **cuestiona** el aumento por simetría exacta (copias fuera de distribución, Lawrence 2026); apoya fronteras reales sin etiqueta (L3).
- **A5:** apoyo débil: las semillas de Set Transformer generan salidas coordinadas; sin evidencia de ganancia en generalización.
- **A6:** apoyo débil: rasgos de sección por ranura (E-S1b) como sesgo físico lineal; no cambia la clase de funciones.
- **A7, A8:** sin efecto (híbridos).
