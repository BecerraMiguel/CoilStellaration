# L8 — Exploración: técnicas fuera de A1–A8

Fichas: `xu2025_ley_escala_autosupervisada`, `toscano2025_muestreo_adaptativo`, `wang2022_perdida_maximo`, `chen2026_soap_operadores`, `gorishniy2026_muon_mlp`, `abreu2025_curvatura_y_lote`,
`wang2025_profundidad`, `kadra2021_regularizacion`. Las menciones sin ficha se leyeron en las secciones que se citan. **[inf.]** = inferencia nuestra. Guiones de las medidas propias (NumPy, solo lectura, sin `test`): `reparto.py`,
`orbita.py`, `simetrias.py` y `cobertura*.py` en `data/literature/L8_exploracion/` (solo local).

## 1. Conclusiones
1. **No hemos encontrado una técnica con evidencia suficiente para prometer ε a la mitad.** Ninguna está probada en un problema como el nuestro: un pase, pérdida física con hinges y un máximo como métrica.
2. **El límite medido es de generalización**, así que las candidatas se ordenan por eso. L4: 65.7 % de strict en filas de entrenamiento sanas frente a 31.7 % en validación. Nuestro cálculo, en rejilla gruesa: 71.8 y 37.5 %.
   El diagnóstico E6 debe confirmarlo.
3. **Matiz que cambia el orden.** En las fronteras mezcladas, que nunca se repiten, la red cumple solo el 31.5 %. Ahí no se memoriza: o falla el ajuste a esa distribución, o son imposibles. Optimizador y profundidad ayudarían por
   esa mitad del batch, no por la etiquetada.
4. **La candidata ajena a A1–A8 más coherente con los datos es elegir qué fronteras nuevas se entrenan** (X1). Después, optimizador en el espacio de pesos (X2) y profundidad a iguales parámetros (X3).
5. **Descartaríamos ya**: norma p alta o máximo duro, aumento por simetrías, promedio por vistas simétricas, float64 y refuerzo. Las tres primeras, con datos propios o evidencia directa en contra.

## 2. Medidas propias
Receta D-026/D-027, seed 1. 400 filas sanas por grupo; ε en rejilla 32×64 de medio periodo. «Mezclas» = fórmula de la receta con requisitos heredados. IC por bootstrap de instancias, no de fronteras: son algo optimistas.

| | Entrenamiento | Validación | Mezclas |
|---|---|---|---|
| Strict aproximado [IC 95 %] | 71.8 % [67, 76] | 37.5 % [33, 42] | 31.5 % [27, 36] |
| Cumple ε con objetivo ≤ 1.25 % / 1.25–3 % / > 3 % | 52 / 59 / 85 % | 4 / 14 / 64 % | 6 / 8 / 53 % |
| Filas con pérdida 0 | 53 % | 32 % | 26 % |
| En los fallos de ε: máximo, p99, p90 y RMS sobre el objetivo (medianas) | 1.24, 0.97, 0.68, 0.42 | 1.80, 1.38, 0.85, 0.52 | 2.42, 1.92, 1.16, 0.72 |

- **La brecha es mucho mayor en los objetivos exigentes** (52 frente a 4 %; 50 y 53 filas).
- **El batch útil se encoge**: al final, unas 58 de 96 filas dan gradiente.
- **`log1p` atenúa lo difícil**: el tirón de una fila va como √L/(1+L). Es ~33 veces menor que el máximo en el 10 % peor de las mezclas.
- **La cobertura crece despacio**: distancia a la frontera de entrenamiento más cercana ∝ N^−0.137. Con ×5.7 fronteras iguales, ×0.79.
- **Correlación parcial** entre esa distancia y ε/objetivo, a igual objetivo: 0.66 en validación y 0.42 en entrenamiento. Parte es dificultad y parte, cobertura.
- **Simetrías.** Desplazar medio periodo y reflejar Z son simetrías exactas del problema (comprobado a 1e-13). No sirven para ampliar datos: solo el 1 % de las fronteras de validación queda más cerca de una copia transformada.
  La red no las ha aprendido: en vistas transformadas cumple ε el 1–4 % frente al 39 %, y con el sentido de θ invertido, el 16 % (120 instancias). Esto último confirma por otra vía el hallazgo de L5.

## 3. Candidatas
Notas de 1 a 5, 5 = mejor (coste 5 = barato; refutar 5 = fácil). **Efecto** = lo que esperamos sobre ε en validación. Es un juicio nuestro, no una medida. «Ajuste» y «General.» = resultado del diagnóstico que la favorece.

| # | Candidata | ¿Ajena a A1–A8? | Efecto | Evid. | Coste | Pureza | Refutar | La favorece | Veredicto |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Cola de fronteras frescas priorizada por progreso | Sí | 3 | 3 | 4 | 5 | 4 | General. | **X1** |
| 2 | SOAP o Muon en las matrices de pesos | Sí | 3 | 3 | 3 | 5 | 4 | Ajuste; en general., solo con batch fresco | **X2** |
| 3 | Más profundidad a iguales parámetros | Sí | 2–3 | 2 | 4 | 5 | 5 | Ambas, con datos frescos | **X3** |
| 4 | Batch creciente según la escala de ruido | Sí | 2 | 3 | 4 | 5 | 5 | Ajuste | Medir en X0; decide X2 |
| 5 | Decaimiento de pesos (hoy no hay) | Sí | 2 | 2 | 5 | 5 | 5 | General. | Añadir a X3 como criba |
| 6 | Profesor LM fuera de línea sobre fronteras frescas (iteración de experto) | En parte (A4, E3 de L3) | 3 | 2 | 2 | 5 | 3 | General. | Aplazar; útil para dar requisitos alcanzables |
| 7 | Pesos por punto hacia el pico (exponencial, CVaR) | Sí | 1–2 | 3 | 5 | 5 | 5 | Ajuste | Solo 1 criba corta |
| 8 | Norma p alta o máximo duro | Sí | 1 | 4, en contra | 5 | 5 | 5 | Ninguna | **Descartar** |
| 9 | Bucle con pesos compartidos (TRM, equilibrio profundo) | Sí | 2 | 2, mixta | 3 | 5 | 4 | General. | Aplazar tras X3 |
| 10 | Promedio de pesos entre seeds, ensembles, TabM, destilarlos | Sí | 1–2 | 3 | 3 | 5 | 5 | Varianza entre seeds (E4) | Descartar salvo E4 ≥ 3 puntos |
| 11 | Aumento o promedio por simetrías exactas | Sí (cerca de L7) | 1 | 4, en contra aquí | 4 | 5 | 5 | General. | **Descartar** con medida propia |
| 12 | Hiperred o FiLM con los requisitos | Sí | 1–2 | 2 | 4 | 5 | 4 | Ajuste | Descartar por ahora |
| 13 | Embeddings numéricos o Fourier de la entrada | Sí | 1–2 | 2 | 4 | 5 | 5 | Ajuste | Detrás de las entradas geométricas de L5 |
| 14 | float64 y trucos de precisión extrema | Sí | 1 | 4, otro régimen | 2 | 5 | 5 | Ajuste | **Descartar** |
| 15 | Gauss–Newton o LM completo en el entrenamiento | En parte (E3 de L3) | 2 | 3 | 1 | 5 | 3 | Ajuste, con batch grande | Solo si X0 lo apoya |
| 16 | Ajuste por refuerzo | Sí | 1 | 1 | 2 | 5 | 3 | Ninguna | **Descartar** |
| 17 | Más anchura usando pesos en fp16 (caben ~26 M en 50 MiB) | Sí | 1–2 | 2 | 3 | 5 | 4 | Ajuste | Solo con datos nuevos |

**Motivos de las aplazadas y descartadas**
- **6.** `anthony2017thinking` (§3.2) advierte de que los objetivos imitados deben pesar lo que cuesta cada error. Un MSE sobre bobinas refinadas no lo hace, y strict se pierde con 0.05–0.5 mm. `luo2024selfimproved` es combinatorio,
  sin gradiente del objetivo; nosotros sí lo tenemos. Su valor aquí sería obtener requisitos que se pueden cumplir en fronteras sin etiquetar, es decir, A4.
- **8.** `wang2022l2`, Tabla 2: L8 da 53.6 % de error y L16, 113 %, frente a 3.5 % con L2.
- **9.** Ver `wang2025_profundidad.md`. Sin medir el residuo, iterar no corrige.
- **10.** Dispersión de ln ε: 0.10 entre seeds y 0.71 entre instancias (L6). El mejor de 6 por oráculo gana 5.4 puntos (L4); la media no puede aspirar a mucho.
- **11.** La teoría promete multiplicar los datos por el orden del grupo (`tahmasebi2023exact`) y hay mejoras de 1.4 a 142 veces con 512 muestras en EDP (`brandstetter2022lie`, Tablas 3 y 4). El supuesto es que
  los datos se repartan por las órbitas, y aquí no ocurre. Promediar las 8 vistas hunde el acierto al 1 %.
- **12.** `lazareva2026lossconditional`: FiLM mejora cuando el parámetro cambia la ecuación y **empeora** cuando solo cambia los pesos de la pérdida. Nuestros requisitos se parecen a lo segundo.
- **13.** `gorishniy2022embeddings`: mejoras modestas en tabular, con un banco que los autores reconocen favorable a árboles. Nuestras entradas son coeficientes suaves.
- **14.** `xu2025fp64` trata un fallo de L-BFGS que se para antes de tiempo. `michaud2022precision` estudia errores cerca del límite numérico. Nosotros fallamos por un factor 1.8, no por el séptimo decimal.
- **16.** Las cuatro métricas son diferenciables. Estimar el gradiente por muestreo solo añade varianza **[inf.]**.

## 4. El mejor caso en contra
1. **Más datos iguales rinden poco** y X1 depende de que elegirlos rinda más. Con dimensión efectiva ~7, incluso ×5.7 fronteras apenas acercan los vecinos.
2. **Priorizar puede llenar el batch de casos imposibles.** Si las mezclas difíciles no tienen solución con los requisitos heredados, X1 entrena ruido. Por eso se acota la banda de ratios y se usan fronteras reales.
3. **La distancia también marca dificultad**: la correlación existe en filas de entrenamiento (0.42). Más cobertura no arregla un plasma intrínsecamente difícil.
4. **Los mejores resultados de SOAP son en problemas rígidos con derivadas** y batch grande; en MLP tabular, medido en test, empata con AdamW (7/4/6). `even full` ya falló, aunque actuaba en otro espacio.
5. **La profundidad no ayudó con datos fijos** en el propio artículo que la defiende.
6. Las recetas públicas comparten MLP, datos y optimizador: que fallen en las mismas instancias no distingue entre estas hipótesis.

## 5. Experimentos propuestos para la Fase 5
Métrica común: strict, S y mediana de ε/objetivo en **sanos** de `val-full`, más strict en 400 filas de entrenamiento fijas. Control: receta D-026/D-027 con θ canonicalizado (E0 de L5) si ese cambio se adopta antes. 1 unidad = 75 min de T4.

### X0. Tres medidas sin entrenar (primero; ~1 h de T4, estimado)
- **Escala de ruido** del gradiente en filas etiquetadas y en mezclas, en dos checkpoints.
- **Qué mezclas son posibles:** LM sobre 200 mezclas falladas. Si resuelve ≥ 80 %, el fallo es de la red; si < 40 %, hay que cambiar los requisitos antes de X1.
- **Frontera nueva o requisito nuevo:** strict en fronteras de entrenamiento con los requisitos de otra fila **de la misma frontera**, interpolados. Si se parece al de entrenamiento, la brecha es de fronteras.
- **Decide:** ruido ≫ 96 → batch creciente antes que SOAP. Mezclas imposibles → X1 solo con fronteras reales.

### X1. Cola de fronteras frescas por progreso
- **Hipótesis:** a igual cómputo, elegir fronteras con ε/objetivo entre 1 y 3 baja ε en validación más que elegirlas al azar.
- **Cambio:** reserva de 20,000 fronteras frescas (reales no usadas, E2 de L3, y mezclas del mismo sentido de θ). En la mitad «fresh»: 80 % priorizado en esa banda y 20 % uniforme. Red, pérdida y pasos iguales.
- **Control:** la misma reserva con muestreo uniforme. Sirve a la vez de E2 de L3: no se paga dos veces.
- **Coste:** 2 cribas (2 unidades) y 2 + 2 seeds si pasa: ~6 en total.
- **Abandono:** tras la criba, menos de un 10 % de bajada del exceso mediano de ε; con 3 seeds, menos de 3 puntos de strict.

### X2. Optimizador en el espacio de pesos
- **Hipótesis:** precondicionar cada matriz baja ε en fronteras no vistas a igual tiempo de T4.
- **Cambio:** SOAP (autovectores cada 10 pasos) o Muon en las 12 matrices de los bloques; Adam en el resto.
- **Control:** Adam con igual tiempo de reloj y 2 tasas de aprendizaje.
- **Coste:** medir 200 pasos; 4–5 cribas de 30,000 pasos (~2 unidades); 3 seeds de la ganadora (3–6 según el sobrecoste).
- **Abandono:** más del doble de tiempo por paso, o mejora en entrenamiento sin un 10 % de bajada de la mediana de ε/objetivo en validación.

### X3. Profundidad y decaimiento
- **Hipótesis:** 24 bloques de 384 generalizan mejor que 6 de 768 con ~7.2 M de parámetros, si el batch trae fronteras nuevas.
- **Cambio:** 12 × 544 y 24 × 384. Aparte, decaimiento de 0.01 y 0.1 sobre la red actual.
- **Control:** 6 × 768 con los mismos datos (los de X1 o E2 de L3). **Coste:** 4 cribas (4 unidades) y 2 seeds de la mejor (2).
- **Abandono:** ninguna baja la mediana un 10 % en la criba ni sube 3 puntos con 3 seeds.

**Orden:** X0 → X1 → X2 → X3. Las cribas de 1 seed solo sirven para abandonar: con una seed no se declara ninguna mejora. Si E6 dijera «límite de ajuste», X2 pasa delante y X1 detrás.

## 6. Lo que no hemos podido establecer
- Ningún trabajo leído mide muestreo de instancias, SOAP o profundidad con pérdida física de hinges y un máximo.
- No sabemos qué parte de las mezclas falladas tiene solución (X0 lo mide).
- No hay coste medido de SOAP ni de Muon en nuestra red.
- Los exponentes de `xu2025amortized` vienen de problemas pequeños, con un máximo de ~4,000 ejemplos.
- La receta usa `optax.adam`, sin decaimiento, aunque nuestros documentos dicen AdamW. No hemos comprobado el código original.

## 7. Apuestas A1–A8

| Apuesta | Efecto de estas fichas |
|---|---|
| A1 | Neutral; es condición de todo |
| A2 | **Apoyada** (Chen, Fig. 14: la física sola basta). No subir el exponente de la pérdida (Wang 2022) |
| A3 | Sigue descartada para las bobinas. Las simetrías no amplían datos; el sentido de θ de la entrada sí merece arreglo (L5) |
| A4 | **Apoyada en «datos por física»**, con matiz: importa cuáles, no solo cuántos. Añadir etiquetas a la física no aporta (Chen) |
| A5 | Sin evidencia nueva |
| A6 | Sin evidencia nueva |
| A7 | Neutral |
| A8 | Cuestionada la versión sin física (bucles con pesos compartidos). Como híbrido, sin cambios |
