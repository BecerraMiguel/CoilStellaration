# L1 Optimización clásica de bobinas: síntesis

## 0. Alcance y límites de la lectura

Fichas (9): `landreman2017_regcoil`, `zhu2018_focus`, `landreman2016_eficiencia`, `kappel2023_longitud_gradiente`, `kappel2026_complejidad_filamentos`, `wechsung2022_cuasisimetria`, `giuliani2024_quasr_globalizacion`, `panici2025_corriente_superficial`, `gil2026_xcoil`.
- Citas en `refs.bib` (14 entradas), verificadas con `check_references.py`: 14 verificadas, 0 con problemas.
- Leídos enteros: REGCOIL (menos el Apéndice A), FOCUS, Landreman–Boozer (las partes citadas), Kappel 2023 y Gil 2026 (sin la parte estocástica).
- Lectura parcial: Kappel 2026, Giuliani 2024 y Panici 2025. Wechsung 2022: **solo el manuscrito de 3 páginas**, sin el suplemento.
- **NESCOIL (Merkel 1987) no se pudo leer** (de pago, sin arXiv); se usa la descripción de Landreman 2017 y de Panici 2025.
- Jorge et al. 2023 (una etapa) se leyó de forma parcial y McGreivy et al. (sección finita) solo en el resumen; SIMSOPT (JOSS) solo se hojeó. Se citan en este texto pero no tienen ficha.
- Cifras «propias»: cálculo con `pyarrow` sobre las filas de **evaluación** del subset `results` con métricas DESC (solo describe las referencias; no se usa para entrenar ni seleccionar).
- «Sanos» = d_CP ≥ 0.05 a, d_CC ≥ 0.02 a, a·κ < 10, ε_max < 0.5 (aproximación de `is_degenerate`, no el código exacto): track fijo 2,271 de 2,771 filas; variable 6,997 de 8,058.

## 1. Respuestas

**1.1 Objetivos: flujo cuadrático medio frente a máximo.**
- Todos los códigos leídos minimizan una **media cuadrática**: χ²_B = ∫B_n² (REGCOIL, NESCOIL); f_B = ½∫(B·n/|B|)² (FOCUS, y el mismo en Wechsung 2022 y en Jorge 2023, Ec. 19, con una corriente fuera de las variables para evitar I → 0); suma de cuadrados en XCoil.
- El máximo se reporta como diagnóstico (Wechsung: 3.3×10⁻³ con 18 m de bobina y 1.6×10⁻⁴ con 24 m), pero **ningún paper leído lo optimiza**.
- REGCOIL muestra que su solución también domina en los máximos (Fig. 7c–d) y avisa de que no hay una razón fundamental para ello.
- XCoil hace la observación más útil: la suma de cuadrados está dominada por los puntos de la frontera con mayor campo normal; para acercarse a la media del valor absoluto reponderan cada residuo por 1/|r| (IRLS) en cada iteración externa (Sec. 3.3).
- Consecuencias para un benchmark que puntúa el máximo y fija el objetivo en lo que alcanzó DESC (lo medido y lo inferido, separados):
- **Medido (cálculo propio): el máximo es ~7.5 veces la media** en la referencia. Mediana de ε_max/ε_mean en sanos: 7.5, p10–p90 de 5.3 a 12.0 en el track fijo (7.5 y 5.2–12.2 en el variable).
- ε_max mediano 3.4 % y ε_mean mediano 0.39 % en el fijo. Inferencia: una mejora de la media que no toque las colas no mueve el strict.
- **Los papers muestran** que el pico se localiza donde las bobinas están más cerca: Kappel 2026 (Figs. 12–13) ve un error dominado por ripple, en franjas poloidales y en el lado interior, que baja más de dos órdenes de magnitud con bobinas más largas; Wechsung describe un error oscilatorio por la naturaleza discreta de las bobinas.
- Es inferencia nuestra que el máximo de las predicciones de la red caiga ahí; no está medido (ver E3).
- Nuestra pérdida de campo (`losses.py`: hinge cuadrático sobre ε/objetivo con umbral θ = 0.85) **ya es un L∞ blando**: solo recibe gradiente de los puntos por encima de 0.85 del objetivo, coherente con la crítica de XCoil a la suma de cuadrados.
- Riesgo opuesto: al inicio pocos puntos activan el hinge y la señal es escasa (la receta ya entrena 3,000 pasos de MSE antes).
- Escala: los ε_max de los papers de precisión (10⁻⁴–10⁻³) son uno o dos órdenes menores que el ε_max mediano del benchmark (3.4 %). El benchmark no exige precisión física, exige reproducir la calidad local del optimizador de referencia.

**1.2 Parametrizaciones y preacondicionamiento.**
- *Curvas de Fourier libres* (FOCUS, SIMSOPT, DESC, XCoil): 4 armónicos bastan para una elipse rotante (FOCUS Fig. 4a); 16 en Wechsung; XCoil usa 12 y de 12 a 16 apenas cambia ε (App. E), mientras que la torsión crece. Giuliani sube a 16 porque pocos modos limitan lo alcanzable. Nuestro dataset usa orden 7.
- *Superficie de bobinado y potencial de corriente* (NESCOIL/REGCOIL): problema **lineal y convexo**, solución única, N_F ≈ 12 basta (REGCOIL Fig. 6); regularizar con una cantidad física (∫K², inverso de la distancia entre bobinas) en vez de truncar Fourier evita la dependencia de las coordenadas (REGCOIL Sec. VII). Coste: el corte en filamentos pierde precisión (Panici Fig. 9 frente a Fig. 8; sin cifras).
- *Pesos por modo*: FOCUS minimiza un ancho espectral M = Σ nᵖ|X_n|² solo con variaciones tangenciales (condensación espectral, Sec. 3.5); XCoil amortigua con D = diag((1+orden)²): **la solución llega con la mitad de tiempo y menor ε** que sin amortiguar, y mejor tiempo/ε que la continuación 4→8→12 (Sec. 3.4, App. E). Argumento físico (XCoil): un ripple de onda corta decae en una longitud de onda y apenas llega al plasma, pero cambia mucho la curvatura.
- *Segundo orden*: FOCUS usa descenso de mayor pendiente y no converge ni a τ = 10⁶ (Sec. 5.1); XCoil usa Gauss–Newton con Levenberg–Marquardt y Lagrangiano aumentado, y es unas mil veces más rápido (resumen).
- Lectura nuestra: el problema está muy mal condicionado, y por eso los optimizadores de primer orden tardan tanto. Para una red, el mal condicionamiento se vería en lo sensible que es ε a pequeños errores de las bobinas, no en el coste del entrenamiento.
- Jorge et al. 2023 (lectura parcial): BFGS con derivadas analíticas respecto de las bobinas (396 variables con 4 bobinas de 16 modos, Sec. 2) y diferencias finitas para la superficie.
- McGreivy et al. (solo el resumen): al pasar de filamentos a bobinas de sección finita, las posiciones óptimas cambian unos 2.5 mm en promedio (W7-X); supera la tolerancia con la que se pierde el strict (0.05–0.5 mm, hecho de nuestra Fase 1); es un recordatorio de que el benchmark es un problema de filamentos y no de ingeniería.
- *Posiciones en lugar de coeficientes* (Giuliani, Sec. 2.2): DFT de anclajes espaciales con cotas físicas, y reordenar los anclajes en sentido antihorario para evitar bobinas enredadas.
- Transferencia a una red: todo lo anterior son preacondicionadores de un **optimizador**; que sirvan como escala de la capa de salida de una red entrenada con Adam es una hipótesis (E2).

**1.3 Estructura del operador corrientes → B·n.**
- Mal puesto: se pueden añadir tramos de ida y vuelta sin cambiar el campo en el plasma (REGCOIL Fig. 1); sin regularizar, la solución diverge al subir la resolución (Sec. IV).
- **Decaimiento exponencial con la distancia**: para el operador de transferencia en geometría cilíndrica σ_{m,n} ≈ (a_P/a_C)^m (Landreman–Boozer Sec. V, Ec. 31); para W7-X los valores singulares decrecen aproximadamente exponencial, más rápido cuanto más lejos la superficie de control (Fig. 14c). Para d_CP/a entre 0.5 y 1, a_P/a_C = 1/(1 + d_CP/a) cae entre 0.67 y 0.5: la amplitud de un modo poloidal m se atenúa como 0.5^m–0.67^m al viajar de la bobina al plasma (aritmética nuestra sobre la fórmula cilíndrica).
- El operador de inductancia **favorece escalas cortas** (σ_{0,n} ∝ n², Ec. 37): el campo lo genera el gradiente del potencial, no el potencial. Por eso el SVD truncado da bobinas más retorcidas (REGCOIL Sec. V).
- Consecuencia inferida (no medida): el error de una red en los modos altos de una bobina casi no se ve en ε pero sí en κ y d_CC.
- Inferencia análoga: los fallos de ε vendrían de errores de baja frecuencia (posición, corriente, forma global) más el ripple entre bobinas contiguas.

**1.4 Límite físico y rasgos baratos de la frontera.**
- **L_∇B** (Kappel 2023): R² = 0.941 entre min L_∇B en la LCFS y la distancia bobina-plasma de REGCOIL (>40 configuraciones; Fig. 7); para filamentos en QUASR R² = 0.944 (0.644 si se normaliza por R0 en lugar de a), y con frontera aleatoria la correlación es moderada y hay mucha dispersión: dos equilibrios con el mismo min L_∇B/a (0.710, 0.707) tienen d_cs/a de 0.839 y 0.486 según dónde cae el mínimo (Kappel 2026, Fig. 23). Es un indicador de **dificultad de la frontera**, no de ε exacto. **Necesita B y ∇B en la frontera** (un equilibrio), no solo los coeficientes de Fourier.
- **Secuencias de eficiencia y de factibilidad** (Landreman–Boozer): proyectar el B_n que hay que cancelar sobre los vectores singulares y dividir por σ da la amplitud necesaria; si crece, no es controlable con bobinas en esa superficie. W7-X está justo en el límite (Fig. 19c–d). Para vacío sin corriente de plasma, el B_n^fix del campo toroidal ∝ 1/R es **función explícita de la geometría de la frontera**; es nuestra hipótesis que su espectro explique parte de ε (no verificado).
- **ε alcanzable es predecible**: un paper acompañante de XCoil que no hemos leído dice R² ≈ 0.9 prediciendo el ε que alcanza una solución (Gil 2026, App. H.7); no es verificable aquí.
- Pregunta para el coordinador: como **entrada** dentro del grafo ONNX, L_∇B o la secuencia de factibilidad serían física en el grafo (hay que resolver un campo o un SVD) y salen del Track A; B_n^fix analítico (normal y R) es geometría, pero el contrato «sin física» del proyecto habría que interpretarlo. Como **objetivo auxiliar de entrenamiento** no hay conflicto. Hay una versión casi gratuita: las columnas `regcoil_metrics/*` del subset `results` ya contienen el ε que REGCOIL alcanza para cada (frontera, requisito).

**1.5 Mínimos múltiples y arranques.**
- REGCOIL/NESCOIL son convexos y no necesitan arranque; los filamentos no son convexos.
- FOCUS: círculos de 0.75 m; con radios iniciales distintos el error final es casi igual, pero en un solo caso (Fig. 4c) y sin detalle.
- Wechsung: **8 arranques y se elige el mejor** (30 min en 8 núcleos por problema).
- Giuliani: la calidad del mínimo depende mucho del ruido de arranque (el mejor fue 0.01 m y no se sabe a priori); el problema **empeora con la longitud**; hay duplicados por simetría (reflexión en Z, rotación de medio periodo) y valles donde el progreso se frena tras miles de iteraciones.
- Panici: el resultado filamentario depende mucho del número de bobinas y de las posiciones iniciales (opinión de los autores, sin medida).
- XCoil resuelve una vez desde un único arranque y lo declara: es un mínimo local que depende del arranque (Sec. 2.4).
- Encaja con lo nuestro: multimodalidad real entre soluciones (0.59 a) y paisaje local benigno (LM en grafo llega a ~100 %).

**1.6 Qué tienen en común los coilsets con ε bajo.**
- *Literatura*: bobinas **más largas** (Wechsung: 3.3×10⁻³ → 1.6×10⁻⁴ de 18 a 24 m; Kappel 2026: más de dos órdenes de magnitud de reducción del máximo al salir del régimen de ripple); **más bobinas** y equiespaciadas (FOCUS Sec. 5.1 y 3.4); **menos periodos de campo** (Kappel 2023: las 9 configuraciones con más separación son de 1–2 periodos); fronteras con **L_∇B grande**.
- *Datos nuestros* (referencias DESC, track fijo, sanos, n = 2,271; correlación de Spearman con log ε_max): d_CP/a **−0.62** (más lejos, menos ε), longitud media de bobina/a **−0.59**, d_CC/a +0.35, a·κ −0.25.
- Track variable, sanos (n = 6,997): terciles de ε_mean con d_CP/a mediano 0.96 (tight), 0.88 (medium), 0.75 (loose) y longitud/a 30.8, 31.2, 21.4; N_C: ρ = −0.10; una regresión lineal con estas variables más N_FP explica R² ≈ 0.40 de log ε_max.
- **Lectura (inferencia)**: es un efecto de selección, no causal. Los casos con ε bajo serían las fronteras fáciles (L_∇B grande), donde DESC pudo tener bobinas lejanas y largas a la vez; a frontera fija, acercar las bobinas baja ε (REGCOIL, Kappel).
- Consecuencia: la dificultad de la frontera explica buena parte del ε objetivo, pero **ε objetivo ya es una entrada de la red**; el reto no es saber la dificultad sino llegar a ella.

## 2. Ventajas y desventajas de las técnicas

| Técnica | Ventajas | Desventajas |
|---|---|---|
| Media cuadrática normalizada (FOCUS, Jorge, Wechsung) | Estándar, diferenciable, comparable | Dominada por picos o ignora la cola según el caso; no es el máximo |
| IRLS / hinge relativo (XCoil, nuestra receta) | Se acerca a L1 o a L∞ sin salir de mínimos cuadrados | Gradiente escaso al inicio; sin garantía de optimizar el máximo |
| Potencial de corriente (REGCOIL) | Convexo, único, rápido, curva de Pareto | Error de discretización al cortar; no admite κ, d_CC; es híbrido si va en el grafo |
| Amortiguamiento de Fourier (1+o)² | Mitad de tiempo, menor ε sin continuación | Es un preacondicionador de solver, no probado como escala de salida de una red |
| Parametrización por posiciones (Giuliani) | Cotas físicas, DFT lineal | Mismo espacio de soluciones; solo cambia el condicionamiento |
| Multiarranque (Wechsung ×8) / vecinos (XCoil ×8) | Mitiga mínimos locales | Coste ×K; en inferencia es retrieval o multi-hipótesis |
| Cabezas auxiliares (L_∇B, REGCOIL ε, B_n^fix) | Sin física en el grafo; baratas con las etiquetas del dataset | Hipótesis no probada; la dificultad ya entra por ε_max objetivo |

## 3. Mejor caso en contra de la idea principal (un modelo puro, un pase, con física solo al entrenar)
1. **Todo sistema ML publicado con éxito usa un pulido local.** El único modelo ML de la lista (XCoil, 200,000 diseños de entrenamiento, vecinos más cercanos + 3 MLP) obtiene un ε **3.4 veces el del solver** (mediana) *a pesar* de 8 pasos de LM, y solo funciona bien cerca de las configuraciones que ha visto (App. H.6–H.7); nuestro propio modelo puro excede el objetivo de ε en 85–91 % (mediana), un factor ~1.9. No son comparables (su ε es media del valor absoluto, otro dataset y límites), pero apuntan al mismo cuello de botella: **precisión local, no datos**.
2. **El objetivo está en el borde de lo factible.** Los objetivos son las métricas que alcanzó la referencia, y esta se queda exactamente sobre las cuatro restricciones: una red que da un error de forma ~0.05–0.5 mm pierde el strict. Inferencia: el operador está mal condicionado (σ ∼ (a_P/a_C)^m), así que pequeñas variaciones de las bobinas cercanas cambian el máximo localmente.
3. **La solución no es única** (0.59 a entre soluciones con requisitos casi iguales), y el multiarranque que usan Wechsung y XCoil es justo lo que un pase único no tiene. Las seeds de nuestro modelo fallan casi en las mismas instancias (63 % sin resolver por ninguna): la literatura no resuelve si el cuello es la multimodalidad (A5) o la precisión; si fuera lo primero, inferimos que una red mayor tampoco ayudaría.
4. **Las ideas de esta síntesis (cabezas auxiliares, escalas por modo) son pequeñas frente a un salto de 1.9× en ε.** Ninguna de las técnicas leídas atacó el máximo en un modelo de un pase; extrapolarlas desde optimizadores es una hipótesis (supuesto a cumplir: que el error de la red esté limitado por condicionamiento de la salida y no por capacidad de representar el mapa).

## 4. Encaje con lo medido
- 97 % de los fallos en sanos incluyen ε: coherente con 1.1 y con XCoil (ε es lo peor ajustado) y con Kappel 2026 (el máximo lo fija el ripple local).
- Solo el 4 % de los incumplimientos está a menos del 5 %: el problema no se arregla con márgenes (XCoil usa márgenes de unos pocos por ciento que solo absorben la tolerancia del solver y el redondeo, en su discusión de límites).
- Menos MSE no da más nota: coherente con que ningún paper clásico optimice error de coeficientes; todos optimizan B·n.
- La referencia DESC tiene ε_max/ε_mean ≈ 7.5: una red que reproduzca «la forma» pero con error aleatorio de bobinas dará colas mayores en el máximo que en la media.

## 5. Experimentos propuestos para la Fase 5 (T4: ~75 min por seed y brazo)

**E1. Cabezas auxiliares de dificultad (A6, sin física en el grafo).**
- *Hipótesis*: supervisar la dificultad de la frontera (log ε_max y log ε_mean de `regcoil_metrics`, y el espectro de B_n^fix(1/R) en modos (m, n) ≤ 4) mejora la representación y reduce el exceso de ε en sanos.
- *Cambio exacto*: una cabeza lineal desde el último bloque, con pérdida ponderada 0.1 en las dos fases; se elimina al exportar a ONNX.
- *Control con los mismos parámetros*: la misma cabeza con etiquetas **barajadas entre fronteras**.
- *Prueba previa gratis* (CPU, < 1 h): correlación parcial entre la etiqueta y el exceso de ε de los checkpoints actuales; si < 0.2, no se lanza.
- *Métrica*: strict y S en sanos, `val-full`, 3 seeds. *Coste*: 2 brazos × 3 seeds × 75 min = 7.5 h.
- *Abandono*: < +3 puntos de strict en sanos, o el brazo con etiquetas barajadas iguala al real.

**E2. Escala de salida por modo (A6). Retirado por el coordinador.**
- La propuesta original partía de que nuestra red escala la salida con `1.2^-k`. Eso solo vale para los baselines del paper. La receta estandariza cada coeficiente con su
  media y desviación del entrenamiento (`standard_transform`), que ya es una escala por modo ajustada a los datos. Además, `even: full` (Fase 2) probó un preacondicionado más general de la salida y no ayudó (1 seed).

**E3. Diagnóstico y muestreo orientado a la cola (A2).**
- *Paso 0 (sin entrenar, ~0.5 h)*: con los checkpoints actuales en `val-full`, medir dónde cae el máximo de |B·n| respecto de la bobina más cercana. Si < 50 % de los máximos caen a menos de ~0.1 a de ella, se abandona E3.
- *Hipótesis*: el máximo lo fija el ripple cerca de las bobinas más próximas (Kappel 2026); concentrar la rejilla ahí reduce la cola con el mismo coste.
- *Cambio exacto*: para el mismo número de puntos de la rejilla, muestrear con probabilidad ∝ ε actual / objetivo en lugar de uniforme; variante con p-norma (p = 8) sobre ε/objetivo además del hinge.
- *Control*: rejilla uniforme del mismo tamaño. *Métrica*: ε_max/objetivo en sanos y strict. *Coste*: 2 brazos × 3 seeds = 7.5 h.
- *Abandono*: < +3 puntos de strict en sanos.

**E4. Salida por muestras de la curva (A6, opcional).**
- *Hipótesis*: pedir 2N+1 puntos equiespaciados por bobina y aplicar una DFT fija (Giuliani, Sec. 2.2) condiciona mejor que coeficientes escalados.
- *Cambio exacto*: capa final → puntos, DFT lineal fija exportable a ONNX, misma anchura. *Control*: receta actual.
- *Coste*: 1 brazo × 3 seeds = 3.75 h. *Abandono*: diferencia dentro de ±3 puntos.

Total ≈ 26 h de T4 (cerca de una semana de cuota de Kaggle, 30 h/semana). E1 y E3 tienen pruebas previas baratas que pueden ahorrar parte.

## 6. Guía de lectura (para Miguel; en este orden)

**REGCOIL (Landreman 2017), ~2 horas.**
- Lee la Sec. I (por qué existe NESCOIL) y la Sec. II: la Fig. 1 es la intuición de todo el tema (mal puesto).
- Sec. III C: la Ec. 8 es todo el método.
- Sec. V: la Fig. 7 es la frontera de Pareto; el párrafo sobre el SVD y el gradiente del potencial es la clave de la estructura del operador.
- Salta la Sec. IV (Figs. 3–5) salvo la Fig. 6, y el Apéndice A salvo que vayas a implementarlo.
- Sec. VI (W7-X): cómo se traduce a bobinas discretas, con distancias en metros.
- Qué debes sacar: la regularización física es una curva continua indexada por λ; el problema lineal es convexo.
- Qué no dice: nada de filamentos libres ni de aprendizaje; el máximo solo aparece en la Fig. 7c–d.

**FOCUS (Zhu et al. 2018), ~2 horas.**
- Sec. 2.2: la parametrización, idéntica a la nuestra. Sec. 3.2–3.3: el f_B normalizado y por qué hace falta fijar el flujo toroidal.
- Sec. 3.5: condensación espectral, el análogo de nuestro origen de t.
- Sec. 5.1 (Figs. 2 y 4): no converge ni en 10⁶ pasos; mira cómo cambian N_F, N_C y el peso de longitud.
- Se puede saltar la Sec. 4.1 (derivadas) y la 5.3 (LHD).
- Qué debes sacar: el objetivo clásico es la media cuadrática normalizada y el problema es lento incluso con derivadas exactas.
- Qué no dice: solo toca los mínimos múltiples en un caso pequeño.

**Wechsung et al. 2022 (PNAS), ~30 minutos para el manuscrito.**
- Lee las 3 páginas: Fig. 1 (bobinas cortas con 3.3×10⁻³ frente a largas con 1.6×10⁻⁴ de B·n/|B| máximo) y «Materials and Methods» (Ec. 1, 8 arranques, 30 min en 8 núcleos).
- Para saber cómo se imponen curvatura, distancia y longitud necesitas el suplemento de la versión publicada (no lo leímos).
- Ojo: hay otros artículos de Wechsung de 2022 sobre optimización estocástica (no leídos); si buscabas esos, no son este.
- Qué debes sacar: la longitud total de bobina es la palanca principal y el estándar son varios arranques.

**Kappel, Landreman, Malhotra 2023 (y Kappel et al. 2026), ~1.5 horas.**
- Sec. II de 2023: la definición de L_∇B y el ejemplo del hilo infinito (Ecs. 12 y 17). Sec. IV: Fig. 7 (R² = 0.941) y las conclusiones. Salta los apéndices A, C y D.
- De 2026: Sec. II (normalizar por a o por R0 cambia R² de 0.944 a 0.644); Sec. III B con las Figs. 12–13 (régimen de ripple); Sec. IV con la Fig. 23 (dos fronteras con igual L_∇B y distancias muy distintas).
- Qué debes sacar: L_∇B es un indicador de la dificultad de la frontera, no un predictor exacto; el máximo de B·n lo domina el ripple cerca de las bobinas.
- Qué no dice: nada de aprendizaje ni de cómo calcular L_∇B sin un equilibrio.

## 7. Lo que no pudimos verificar y preguntas para el coordinador
- NESCOIL (Merkel 1987) no se leyó; el suplemento de Wechsung 2022 no se leyó; el paper acompañante de XCoil («The ability to build vacuum stellarators is predetermined») no se leyó, y no hay otra fuente para el R² ≈ 0.9 de la predicción del ε alcanzable.
- No se sabe si los equilibrios (VMEC++ o DESC) de las 14,496 fronteras de entrenamiento están disponibles para calcular L_∇B offline; solo se confirmó que el evaluador usa el equilibrio DESC de cada instancia de evaluación.
- No se comprobó que el B_n^fix de un campo ∝ 1/R sea una buena aproximación del B_n que las bobinas deben cancelar en estas fronteras (supone vacío sin corriente de plasma y B0 uniforme); es la hipótesis detrás de E1.
- No se ejecutó ningún cálculo con los papers; todas las cifras de la literatura son las que dan los autores, y las de las filas de referencia son una descripción de las referencias de evaluación.
- Pregunta de reglas: ¿una característica puramente geométrica de la frontera, calculada con operaciones analíticas dentro del grafo ONNX, cuenta como «física en el grafo»? Esta síntesis solo propone cabezas auxiliares de entrenamiento, que no plantean el problema.

## 8. Apuestas A1–A8
- **A1 (métricas JAX)**: neutral; las métricas de la literatura son medias, la nuestra es un máximo. Apoya construir diagnósticos de cola.
- **A2 (pérdida física con margen)**: apoya (todos los optimizadores minimizan física; XCoil usa márgenes de pocos %, nuestro 2 %); cuestiona que la suma de cuadrados sobre toda la rejilla sirva para el máximo (E3).
- **A3 (canonicalizar, descartada)**: neutral; XCoil usa una forma canónica más fuerte pero sin evidencia de que sea decisiva; las simetrías duplicadas de Giuliani son otra razón para no insistir.
- **A4 (hindsight, datos extra por física)**: apoya en parte; XCoil generó 2.04 M diseños, pero su modelo solo funciona bien cerca de lo visto; los datos de QUASR (QA) no valen para QI.
- **A5 (multimodalidad)**: apoya que existe (Giuliani, Wechsung ×8, XCoil ×8 vecinos); no resuelve si es el cuello (la pregunta 4 de la fase).
- **A6 (sesgo físico)**: apoya con matices: REGCOIL, escala por modo (XCoil), espectro de B_n^fix y L_∇B como cabezas auxiliares; el potencial de corriente con corte es híbrido y queda fuera del Track A.
- **A7 (retrieval)**: apoya como híbrido: en XCoil, sobre los casos con diseño guardado factible, el candidato elegido es un vecino guardado en unos dos tercios y una red en el resto (sobre todos los casos, más a menudo una red); con aviso de cobertura.
- **A8 (refinamiento desenrollado)**: apoya como híbrido (8 pasos de LM de XCoil, LM en grafo de otros), nunca como Track A.
