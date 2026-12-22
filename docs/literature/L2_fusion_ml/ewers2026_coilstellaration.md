# CoilStellaration: dataset, benchmark y baselines (Ewers et al., 2026)

- **Referencia:** J.-H. Ewers, S. A. Cadena, N. Foppiani, A. Merlo, «CoilStellaration: A Dataset and Benchmark for Engineering-Aware Stellarator Coilset Generation», NeurIPS 2026, Track de Evaluaciones y Datasets. arXiv:2611.12689 (v1, 9 nov 2026). Clave `ewers2026coilstellaration`.
- **Nivel de lectura:** texto completo, cuerpo y Apéndices A–G (PDF v1 con `pdftotext`; las figuras no se leyeron, solo sus pies). Además: ficha del dataset en HF, `README.md` y `leaderboard/src/about.py` y `submit.py` de upstream (nuestro pin `5b925cf` y `main` de hoy, 2026-12-18; `about.py` y `submit.py` solo cambian en la columna de tiempo y el orden de apertura, no en reglas).
- **Apuestas:** apoya A2 (el paper pide explícitamente objetivos que vean el campo generado) y A4 (datos sin usar); contextualiza A7/A8 (el warm-start es su único experimento híbrido).

## Qué problema resuelve
Aprender f(b, r) → coilset: frontera de plasma b y requisitos r = (d_CC, d_CP, a·κ_max, ε_max) a bobinas filamentarias (Fourier hasta k = 7, 46 DOF por bobina) en un solo pase (Sec. 3.1). Aporta 266,549 muestras, 177,341 coilsets DESC y 14,496 fronteras de ConStellaration (Sec. 2, Apx. D.2).

## Cómo lo hace
- **Datos** (Sec. 2): muestrea requisitos por frontera → warm start REGCOIL (~0.1 CPU-h) → optimización DESC con Lagrangiano aumentado (~1.3 CPU-h, Ec. 1: compromiso longitud/flujo cuadrático con restricciones duras en d_CC, d_CP, κ) → normaliza R = 1 m y B = 1 T. Escalados de variables «exponential spectral scaling» como fuente de diversidad (cita Jang et al., `jang2025ess`).
- **Benchmark** (Sec. 3.1): mismo cálculo DESC al evaluar; v_i y s_i = exp(−v_i/α_i) (Ec. 3–4, Tbl. 9: α = 0.10/0.10/0.10/0.25), media geométrica (Ec. 5), strict con v ≤ 1e-3. Split 95/5 por hash de la frontera. Estratos por terciles del ε medio de la referencia (Sec. 3.1). Los objetivos ε_max son los **alcanzados** por la referencia.
- **Baselines** (Sec. 3.2–3.3, Apx. G): MLP, ResMLP (pre-norm, cabeza de corrientes con inicio a cero), y conjuntos de M = 5; en variable, MaskedMLP y PerCoilMLP. Pérdida: MSE normalizado sobre coeficientes y corrientes; **sin pérdida física** (Apx. G.3, «Physical feasibility is evaluated separately»).

## Resultados (con lugar)
- Tbl. 1 (fixed, N = 2,771, 3 seeds): EnsembleResMLP S = 0.133 ± 0.027, strict 4.4 ± 0.5 %; EnsembleMLP 0.111, 2.7 %; ResMLP 0.076, 3.8 %; MLP 0.067, 2.6 %. Tbl. 2 (variable, N = 8,058): EnsemblePerCoil 0.137, 3.1 %; EnsembleMasked 0.128, 2.9 %.
- Fig. 5: strict 0 % en `tight` para todos y < 0.3 % en `medium`; lo factible está en `loose` (fixed 7–12 %, variable 7–9 %).
- Tbl. 10 (Apx. F.2): mediana de v_ε = 2.1–2.9 y s_ε ≈ 1e-5–1e-4; los conjuntos clavan d_CP y κ (mediana s = 1.00) y tienen d_CC con mediana de violación 0.21–0.25.
- Sec. 3.3: EnsemblePerCoil (variable) alcanza S = 0.18 en (N_FP = 3, N_C = 5), mejor que los baselines fixed dedicados; el paper lo lee como «compartir capacidad no perjudica».
- Sec. 3.4, Fig. 7 y Tbl. 4: 1,289 instancias tight (308 fronteras). Arranque aprendido tras 1 it.: ε_max cumplido 0 %; tras 500 its.: 65 % frente a 47 % (REGCOIL), strict 27 % frente a 18 %; a 1000 its. no hay diferencia (26 % frente a 25 %, p = 0.4).

## Lo que dice (y no dice) sobre reglas
| Tema | Qué dice el paper / README / Space | Dónde |
|---|---|---|
| Un solo pase | «no time-consuming optimization is allowed at inference» | Sec. 3.1, Task |
| Para qué sirve la restricción | Separa el benchmark de la optimización clásica; el progreso es progreso en diseño amortizado de bobinas |  Sec. 3.1, «Benchmark challenges» |
| Definición de «time-consuming», si una iteración en el grafo cuenta | **No lo define.** El contrato ONNX no lo comprueba (solo tensores, metadatos, ≤ 50 MiB) | Space About, upstream `about.py` |
| Datos externos o fronteras sin coilset | **No lo menciona** (búsqueda de «external», «additional data», «unlabeled» sin resultados en el paper completo; tampoco en README ni `about.py`) | todo |
| Exposición al split de evaluación | Declaración obligatoria al enviar (casilla): el modelo no estuvo expuesto al split `eval` de `proxima-fusion/coilstellaration` en entrenamiento, ajuste ni selección | `submit.py` (`NO_EVAL_TRAINING_DECLARATION`); `about.py`, EVALUATION_QUEUE_TEXT, punto 3 |
| Entrenar | README: los objetivos retenidos nunca se ven en entrenamiento (viven solo en `eval`); solo se puntúa `eval` y `train` es para ajustar | README, «What you're benchmarking» y paso 1 |
| Licencia | MIT (dataset y código) | ficha HF, `LICENSE` |

## Filtros de fronteras (Apx. C, Tbl. 5) y las 14,496
- F1: sin error en las 5 etapas previas; F2: solo fronteras optimizadas con VMEC++ o VMEC (fuera las de inicialización cuasi-poloidal o casi-eje); F3: ι_edge > 0; F4: residuo QI finito; F5: N_FP ∈ {2,3,4,5}; F6: equilibrio VMEC++ resuelto con errores de fuerza registrados.
- **El paper no da el recuento tras cada filtro ni dice cómo se pasó de ~158,000 (Tbl. 3) a 14,496.** Dice solo que N_FP = 3 está «deliberadamente sobremuestreado» (Sec. 2).
- Medición nuestra (inferencia, scripts en `data/literature/L2_fusion_ml/scripts_filtros/`): aplicando los mismos filtros que el código `source_configurations.get_constellaration_vmecpp_wout` a la copia local de ConStellaration (182,222 filas) quedan 158,685 sin error, 97,847 con método DESC/VMEC, 97,012 con ι > 0 y QI, y **87,164** con N_FP 2–5 y equilibrio VMEC++. Las 14,496 están todas dentro (16.6 %). Dentro de ese conjunto se usó el 24.3 % de las N_FP = 3 frente a 11–14 % de las demás, y el 24 % de las VMEC frente al 16 % de las DESC; la mediana de QI es parecida (0.0125 usadas, 0.0114 no usadas). No hay umbral visible de QI.

## Baselines: capacidad, datos y sobreajuste
d_h = 512, L = 4, dropout 0.2, M = 5 (Tbl. 13); hasta 600,000 actualizaciones con lote 16, evaluación cada 500 y paciencia 100,000, AdamW 1e-3 → 1e-5 (Tbl. 14); ~0.5 h en 32 CPUs (Sec. 3.2). **No hay barrido de capacidad, ni curva de aprendizaje, ni análisis de sobreajuste, ni ablación de tamaño de datos.** El efecto del conjunto (M = 5) casi dobla S (0.067 → 0.111; 0.076 → 0.133), pero el paper no lo atribuye a varianza o a capacidad. Inferencia nuestra: la «evaluación cada 500» usa por defecto el split `eval` (`TrainConfig.validation = "eval_split"` en upstream); el paper no dice qué split usó para parar.

## Limitaciones y trabajo futuro (Sec. 4)
Bobinas filamentarias, restricciones limitadas, evaluación sobre la frontera objetivo y no sobre el equilibrio de frontera libre; riesgo de exceso de confianza en coilsets generados. Futuro: modelos y objetivos de entrenamiento que tengan en cuenta directamente el campo generado por las bobinas, y combinar aprendizaje con refinamiento numérico (Sec. 4, Discusión). Sec. 3.2: el error de campo es la dirección de mayor palanca; Sec. 3.4: d_CC es «el objetivo más claro» para el modelo.

## Desventajas y límites
Los 14,496 de entrenamiento no están justificados con recuentos; el d_CC muestreado es 0.1–0.7 en los datos y 0.3–0.7 en el texto; α_ε = 0.25 y el máximo sobre la superficie hacen del ε el cuello de botella, y no hay evidencia de un techo.

## Relación con nuestro proyecto
(Inferencia nuestra.) El paper no prohíbe ni autoriza usar fronteras sin coilset; la única restricción verificable es la declaración sobre el split `eval`. Las 711 fronteras de `eval` están en ConStellaration; fuera de las 14,496 hay 72,668 fronteras del mismo conjunto filtrado (N_FP 2/3/4/5: 12,235 / 20,374 / 19,544 / 20,515) que no están en ningún split. Nuestra receta ya supera con holgura los baselines (44 % strict) y el paper pide justo pérdida física. Es Track A puro si el grafo no integra física.

## Idea accionable
Entrenar con 5,808 fronteras reales + hasta 20,374 N_FP = 3 sin coilset (mismos requisitos sampleados de los datos), excluyendo siempre las 711 de `eval` y las que estén a menos de un umbral de distancia a ellas; control: misma receta con solo las etiquetadas. Se abandona si el strict en sanos sube menos de 3 puntos.
