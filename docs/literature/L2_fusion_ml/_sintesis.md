# L2 — Proxima y ML en diseño de fusión: síntesis

Fichas: `ewers2026_coilstellaration`, `cadena2025_constellaration`, `gil2026_predeterminado`, `cadena2026_chord`, `wang2026_tokamak_igs`, `merlo2021_surrogate_vmec`,
`padidar2025_difusion`. Solo mencionados (sin ficha): `gil2026xcoil` (ficha en L1), `pavone2026geometry`, `han2026compactqi`, `rodriguez2026estimating`, `giuliani2025quasr`,
`jang2025ess`, `lion2025stellaris` (no leído, de pago). Lo marcado **[inf.]** es inferencia nuestra; **[med.]** es medición nuestra sobre los datos locales (scripts en
`data/literature/L2_fusion_ml/scripts_filtros/`).

## 1. Conclusiones

1. **Las reglas no prohíben entrenar con fronteras de ConStellaration sin coilset, ni lo autorizan expresamente.** El paper, el README y la pestaña About no mencionan datos externos ni entradas
   sin etiqueta. Lo único verificable es la declaración al enviar: el modelo no estuvo expuesto al split `eval` de CoilStellaration en entrenamiento, ajuste o selección (§2.2).
2. **Hay que excluir las 711 fronteras de `eval`** y, por prudencia, las muy parecidas a ellas. Fuera de las 14,496 hay 72,668 fronteras con los mismos filtros F1–F6, en ningún split **[med.]**.
3. **El paper no explica cómo se pasó de ~158k a 14,496 fronteras.** Documenta los filtros F1–F6 (Apx. C) pero no sus recuentos ni el último paso (§2.3).
4. **El paper no estudia capacidad, tamaño de datos, curvas de aprendizaje ni sobreajuste** en los baselines (§2.4). Nuestro análisis de datos vs. generalización sigue sin referencia externa.
5. **Lo único aprendido «a la bobina» es poco y casi todo híbrido:** los baselines del paper (puros, S ≈ 0.13), el modelo ML de XCoil (vecinos + 3 MLP + 8 pasos LM) y las entradas públicas (§2.1).
6. **El ε alcanzable es muy predecible desde la frontera** (R² de log ε de 0.82–0.92 en la red de Gil y Kaptanoglu, techo ~0.95), pero nadie ha mostrado que la red **pueda construir** las bobinas
   que lo alcanzan sin pulido.
7. **El paper pide justo lo que hace nuestra receta:** modelos y objetivos que tengan en cuenta el campo generado (Sec. 3.2 y 4). No dice nada sobre usar física al entrenar.

## 2. Respuestas a las preguntas

### 2.1 ¿Qué se ha intentado para predecir bobinas o campos con ML, con qué precisión y con qué métrica?

| Trabajo | Qué predice | Cifra | Métrica y lugar | ¿Puro? |
|---|---|---|---|---|
| CoilStellaration, baselines (`ewers2026coilstellaration`) | Coeficientes de bobinas y corrientes, fixed | S = 0.067–0.133; strict 2.6–4.4 % | Media sobre 3 seeds, N = 2,771; Tbl. 1 | sí |
| ídem, variable | ídem | S = 0.081–0.137; strict 2.2–3.1 % | N = 8,058; Tbl. 2 | sí |
| ídem, arranque aprendido de DESC | bobinas + 500 its. DESC | strict 27 % frente a 18 % (REGCOIL) a 500 its. | Tbl. 4, Fig. 7 | híbrido |
| XCoil, modelo ML (`gil2026xcoil`, Tbl. 3, App. H.7) | Bobinas desde la frontera | Distancias OK 89 %; todos los límites 77 %; e ≤ 1e-3 en 38 %; ε mediano 1.4e-3 frente a 4.4e-4 del solver | Casos factibles de alto rendimiento (52,960), ε = media de \|B_n\|/\|B\| | híbrido (vecinos + 8 LM) |
| ídem, todos los casos | ídem | e ≤ 1e-3 en 5.8 %; límites 29 %; ε mediano 3.0e-2 | 389,620 casos | híbrido |
| Gil y Kaptanoglu (`gil2026predetermined`) | log del ε alcanzable y métricas de forma | R² de log ε = 0.82–0.92; techo ~0.95 | Fig. 1b y Métodos; validación por plasma | no predice bobinas |
| Wang et al. (`wang2026igs`) | Corrientes de bobinas PF de tokamak | Mediana 18 A; 56 A al 95 %; 105 A al 99 % | Sec. III.C.4; error absoluto por bobina, I_norm = 7,500 A | puro, mapa casi único |
| Merlo et al. (`merlo2021vmec`) | ι, superficies, \|B\| de VMEC | NRMSE 1.5 % (ι), 3.4 % (\|B\|), 14–19 % (superficies) | Tbl. 4; 2.6–14.7 ms | puro |
| ConStellaration (`cadena2025constellaration`) | Métricas de frontera | R² > 0.97 en 12 métricas | Tbl. 7 | puro |
| CHORD (`cadena2026chord`) | Factibilidad de fronteras (surrogate) | 96.8 % de acierto en 509k | Sec. 5 | puro |
| Pavone et al. (`pavone2026geometry`) | Probabilidad de cumplir distancias | AUC 0.895 fuera de muestra, por configuración | sección del modelo logístico (leída parcialmente) | modelo logístico |
| Entradas públicas (nuestro análisis, `01b_public_results.md`) | Bobinas en un pase | mejor puro 0.487 strict fixed; híbridos ~100 % | CLAUDE.md, instantánea 2026-11-26 | ambos |

Lectura **[inf.]**: en todos los casos las métricas «de campo» o de borde (ε máximo, superficies de flujo, ε medio de XCoil) son las peor ajustadas; las geométricas (distancias, curvatura, longitudes) se
predicen bien (XCoil: R² 0.79–0.98). Las métricas de cada trabajo no son comparables entre sí.

### 2.2 Reglas: «single forward pass», datos externos y exposición
| Pregunta | Respuesta literal o parafraseada | Lugar exacto |
|---|---|---|
| ¿Se permite optimizar en inferencia? | Cita: «no time-consuming optimization is allowed at inference». No define «time-consuming»; no hay comprobación en el contrato ONNX | paper, Sec. 3.1 «Task»; `about.py` |
| ¿Por qué? | La restricción de un solo pase separa el benchmark de la optimización clásica y hace que el avance sea avance en diseño amortizado | paper, Sec. 3.1, «Benchmark challenges» |
| ¿Se permite refinar con DESC después? | Se presenta como otro uso (warm start), no como solución del benchmark; el paper dice que los coilsets son «starting points» y no diseños finales | paper, Sec. 3.4 y 4 |
| ¿Datos externos o fronteras sin coilset en entrenamiento? | **No lo menciona** (ninguna aparición de «external», «additional data» ni «unlabeled» en el paper, el README, `about.py` ni la ficha HF) | todo |
| ¿Qué hay que declarar? | Al enviar, casilla: el modelo no estuvo expuesto al split `eval` de `proxima-fusion/coilstellaration` en entrenamiento, ajuste o selección de modelo | `leaderboard/src/submission/submit.py`, `NO_EVAL_TRAINING_DECLARATION`; `about.py`, EVALUATION_QUEUE_TEXT, punto 3 |
| ¿Qué dice el README sobre el entrenamiento? | Los objetivos retenidos nunca se ven al entrenar; solo se puntúa `eval`; `train` es para ajustar | README, «What you're benchmarking» y paso 1 |
| ¿Han cambiado las reglas? | `about.py` en `main` de hoy solo añade una columna de tiempo y la apertura en variable/tight; la clasificación por frente de Pareto (commit `c60811b`) ya se conocía | comparación con el pin `5b925cf` |

**Conclusión para Track A [inf.]:** usar fronteras de ConStellaration sin coilset con pérdida física no contradice ningún texto leído, siempre que (i) no incluyan las 711 fronteras de `eval` ni nada
derivado de ellas y (ii) se declare en la tarjeta del modelo. Es ambiguo si «expuesto al split `eval`» cubre fronteras *casi duplicadas* de las de `eval`; para tener certeza habría que preguntar a los
autores en el `issue tracker` de upstream, que el propio README ofrece. No hemos preguntado.

### 2.3 ¿Con qué criterio se eligieron las 14,496 fronteras?
- **Documentado** (Apx. C, Tbl. 5): F1 sin errores aguas arriba; F2 método VMEC++ o VMEC; F3 ι_edge > 0; F4 residuo QI finito; F5 N_FP ∈ {2,3,4,5}; F6 equilibrio VMEC++ resuelto. Sec. 2: «NFP = 3 deliberadamente sobremuestreado».
- **No documentado:** recuentos por filtro y cómo se pasó del conjunto filtrado a 14,496. La fila de la Tbl. 3 pone «~158,000» para ConStellaration, que es el número de configuraciones sin error de su Sec. 2.
- **Reconstrucción [med.]** con el filtro de `source_configurations.get_constellaration_vmecpp_wout` sobre nuestra copia (182,222 filas): 158,685 → 97,847 (método DESC/VMEC) → 97,012 (ι > 0) → **87,164** (N_FP 2–5 y equilibrio VMEC++).
  Las 14,496 están todas dentro (16.6 %). Se usó el 24.3 % de las N_FP = 3 y el 11–14 % de las demás; el 24.0 % de las VMEC y el 15.7 % de las DESC. La mediana de QI es 0.0125 (usadas) frente a 0.0114 (no usadas);
  no hay umbral de QI; 550 usadas no tienen registro en la tabla `desc_equilibrium` de ConStellaration. **No encontramos un criterio**; la selección parece muestreo con sobrerrepresentación de N_FP = 3 y VMEC.
- Sesgo adicional (Apx. D.3): el 89.9 % (13,037) de las 14,496 conserva al menos un coilset tras el filtro de calidad; las fronteras de campo que varía rápido (L_∇B pequeño) se retienen menos.
- **Disponible sin usar [med.]:** 72,668 fronteras F1–F6 fuera de ambos splits (N_FP 2/3/4/5: 12,235 / 20,374 / 19,544 / 20,515); 67,991 con equilibrio DESC. La síntesis de L3 cita ~17,500 N_FP = 3 «parecidas a las usadas»; nuestro 20,374 es sin filtro de similitud.

### 2.4 ¿Capacidad, datos, curvas de aprendizaje, sobreajuste?
- Tbl. 13–14: d_h = 512, L = 4, dropout 0.2 (solo ResMLP), M = 5; hasta 600,000 actualizaciones con lote 16 (unos 9.6 M de ejemplos vistos, ~180 pasadas de las 53,206 filas fixed **[inf.]**), paciencia 100,000, evaluación cada 500; ~0.5 h en 32 CPU.
- **No hay** barrido de anchura/profundidad, ni ablación del tamaño de datos, ni curva de aprendizaje, ni análisis de sobreajuste. Lo más cercano: ensamblar casi duplica S (0.067 → 0.111; 0.076 → 0.133) y el modelo variable
  sin especializar iguala o supera al dedicado en (N_FP = 3, N_C = 5) (S = 0.18; Sec. 3.3).
- **Selección de checkpoint [inf.]:** la evaluación periódica del código upstream usa por defecto el split `eval` (`TrainConfig.validation = "eval_split"`). El paper no dice qué split usó; si fue `eval`, los números de Tbl. 1–2
  podrían estar ligeramente favorecidos. No lo medimos.
- Fuera del paper: Merlo 2021 afirma que ~10⁴ muestras bastan en W7-X (discusión; sin curva); XCoil (H.6) dice que su modelo solo funciona cerca de lo visto (aspect ratio o N_FP excluidos fallan); Wang 2026 usa 2.2×10⁶ equilibrios para
  un mapa casi único (ficha `wang2026_tokamak_igs`). Ninguno mide el efecto del tamaño en un mapa no único con precisión de cola.

### 2.5 Preguntas abiertas declaradas que Track A puede contestar
1. «La reproducción del error de campo es la dirección de mayor palanca» (Sec. 3.2) y se piden objetivos que vean el campo generado (Sec. 4). **Ya medido por nosotros:** con pérdida física y márgenes, fixed pasa de 4.4 % (mejor baseline del paper) a 44.4 % strict (test, 3 seeds).
2. Strict = 0 % en `tight` para todos los baselines (Fig. 5). Nuestro desglose por estrato está en `02_fase2_informe.md` (Fig. `r2_strict_by_stratum`); no se verificó aquí la cifra de `tight`.
3. d_CC es el requisito donde el arranque aprendido va por detrás (Sec. 3.4): la receta con hinge y margen ya apunta a él.
4. ¿Un modelo topológicamente general ayuda o perjudica? El paper sugiere que no perjudica (Sec. 3.3); no lo prueba con parámetros iguales.
5. ¿Hasta dónde llega un solo pase sin refinar? El paper presenta el refinamiento como línea futura; es lo que Track A responde sin él.

### 2.6 ¿Dónde está la novedad frente a lo publicado?
- **No** en el número: mejor puro público 0.487 strict fixed; nosotros 44.4 % (test, 3 seeds). No es un récord y no debe presentarse como tal.
- **No encontrada en la literatura leída** (alcance: arXiv 2025–2026, búsquedas por «stellarator + coil + neural/ML/diffusion/physics-informed»; no es una búsqueda exhaustiva):
  1. Entrenar un predictor de bobinas de un solo pase con **métricas físicas exactas y diferenciables** (cuatro) como pérdida, con márgenes y d_CP con signo; los baselines del paper son MSE y XCoil usa vecinos + LM.
  2. Un análisis por **objetivos sanos** (18 % de los de test son degenerados) y por **instancias** (seeds fallan en las mismas): el paper agrega por estrato.
  3. Un estudio de qué limita ε (datos, generalización, precisión, multimodalidad) en un modelo puro, que ni el paper ni XCoil abordan (§2.4).
  4. Uso de **fronteras reales sin coilset** con pérdida física: CHORD y Padidar usan surrogates o evaluadores para fronteras pero no bobinas; XCoil crea 25.7 M configuraciones por mezcla de tres vecinas (XCoil, Sec. 4.3.1)
     y deja los resultados de su modelo con pulido LM.
- XCoil ya hace algo parecido a nuestra mezcla de fronteras (mezclar tres configuraciones vecinas de la misma clase y simetría similar «se comportan como las de QUASR en soluciones completas»; mezclas simples dan formas difíciles de ajustar). Es evidencia a favor de nuestro 50 % de mezcla, y aviso de que la
  mezcla debe ser local.

## 3. Ventajas y desventajas de la idea principal (modelo puro con física al entrenar, más fronteras sin etiqueta)

| Ventajas | Desventajas |
|---|---|
| Responde la pregunta del paper (¿se puede sustituir la optimización?) y no choca con la regla (Sec. 3.1) | Sin evidencia pública de que un solo pase llegue a strict alto: mejor puro 0.487 |
| La pérdida física no necesita etiquetas: 72,668 fronteras sin usar, mismo filtro, licencia MIT | Los requisitos de fronteras sin etiqueta no son «alcanzados por una referencia»: pueden ser inalcanzables [inf.] |
| El ε alcanzable es predecible desde la frontera (R² ~0.9, Gil): la entrada contiene la información | El ε fue lo peor ajustado en XCoil (mediana ×3.4, ε medio) incluso con su base de 2.04 M diseños y pulido de 8 pasos |
| Mezclar fronteras vecinas está respaldado por XCoil (25.7 M configuraciones) | Las fronteras usadas están sesgadas a N_FP = 3 y VMEC; las libres difieren (más DESC, 89.6 %) |
| Exportable a ONNX ≤ 50 MiB; sin física en inferencia | Reglas posiblemente aclaradas en el futuro; ambigüedad sobre fronteras casi duplicadas de `eval` |

## 4. El mejor caso en contra de la idea principal
1. **Los autores no esperan que un pase baste.** El paper cierra diciendo que los coilsets generados son puntos de partida para optimización y validación, no diseños finales (Sec. 4), y su único resultado
   positivo con el modelo es el warm start (Sec. 3.4). XCoil, con más datos y mejor representación canónica, mantiene vecinos + 8 pasos LM. Ambas líneas sugieren que un modelo puro tiene un techo por precisión.
2. **Las entradas públicas puras se saturan igual (0.487 strict) y fallan en las mismas instancias** (`01b_public_results.md`); la unión de todos los puros tampoco pasa de 0.487. Es compatible con un techo de multimodalidad
   o de precisión que más fronteras no arreglan.
3. **Las fronteras sin etiqueta pueden dañar:** el 10.1 % de las fronteras usadas no conserva ningún coilset tras el filtro (Apx. D.3), y las fronteras con L_∇B pequeño se retienen menos. Las 72,668 libres incluyen
   probablemente más casos sin solución en las condiciones del benchmark. Una pérdida con requisitos inalcanzables empuja al modelo a compromisos que el test (objetivos alcanzables por construcción) no premia **[inf.]**.
4. **El mapa de Wang usa 2.2×10⁶ ejemplos para un mapa casi único**; nosotros tenemos 5×10⁴ para uno no inyectivo. Con datos adicionales sin etiqueta no se arregla la no unicidad.

## 5. Encaje con nuestros resultados medidos
- ε está en el 97 % de los fallos sanos y es lo único que falla en el 60–65 %: coincide con el paper (Tbl. 10: v_ε mediana 2.1–2.9) y con XCoil (ε ×3.4). No hay discrepancia de diagnóstico.
- Seeds que fallan en las mismas instancias (63 % sin resolver por ninguna) apuntan a generalización o multimodalidad, no a varianza de entrenamiento. El techo de ~95 % de Gil (casi duplicados con ε mínimo distinto en ~5 % de la varianza)
  es otra medida de «ruido irreducible» pero con otra métrica: no comparable directamente.
- Nuestra receta (44.4 % strict, 32.3 % en sanos) es compatible con que el cuello de botella sea el paisaje de ε y no los datos, que L3/E1 va a medir. Las fichas de este bloque no lo deciden.

## 6. Experimentos propuestos para la Fase 5
(Complementan E1/E2 de L3. Todos con 3 seeds × ~75 min de T4 salvo los de CPU.)

### E-L2-1. Exclusión por vecindad y transferencia de requisitos (CPU, sin entrenar)
- **Hipótesis:** hay fronteras sin usar tan cercanas a las de `eval`/`val` que serían fuga; los requisitos de la frontera etiquetada más cercana son alcanzables en una fracción conocida.
- **Cambio:** para cada una de las 72,668, distancia (coeficientes escalados) a la frontera más cercana de `eval` y de `val-full`; excluir las que estén por debajo del percentil 1 de la distancia train–eval. Para las restantes, asignar requisitos de la etiqueta más cercana y medir en train, con validación cruzada por frontera, el error relativo de cada requisito contra el real.
- **Control:** distribución de la misma distancia entre train y eval (línea base de lo «normal»).
- **Métrica:** fracción excluida; error relativo mediano y p90 de ε_max, d_CC, d_CP, κ transferidos; solo en objetivos sanos.
- **Coste:** minutos de CPU. **Abandono:** si el error mediano de ε_max transferido supera el 20 %, usar requisitos conservadores (ε ×1.2) o no usar fronteras sin etiqueta.

### E-L2-2. Curva de datos (T4)
- **Hipótesis:** el strict en sanos sigue creciendo con el número de fronteras etiquetadas.
- **Cambio:** misma receta con 25, 50 y 100 % de las fronteras de entrenamiento (por frontera, no por fila), mismos pasos y misma red de 7.3 M.
- **Control:** el 100 % es el control; la pendiente en log N es el resultado.
- **Métrica:** strict y S en sanos de `val-full` (nunca `test`). **Coste:** 3 tamaños × 3 seeds × 75 min ≈ 11 h (algo menos con 25 %).
- **Abandono:** si 100 % frente a 50 % difiere menos de 3 puntos de strict en sanos, los datos no limitan: no hacer E2 de L3 y pasar a precisión/multimodalidad.

### E-L2-3. E2 de L3 con tres fuentes de requisitos (T4; solo si E-L2-1 y E-L2-2 lo justifican)
- **Hipótesis:** la fuente de requisitos de las fronteras sin etiqueta importa tanto como su número.
- **Cambio:** brazos con requisitos (a) de la etiqueta más cercana, (b) de una MLP 3×256 que predice los cuatro requisitos desde la frontera (estilo Gil) y (c) (a) con ε_max ×1.2. La mitad del batch viene de las fronteras libres N_FP = 3 filtradas por E-L2-1.
- **Control:** receta actual con el mismo 50 % de mezclas, misma red, mismos pasos.
- **Métrica:** strict y S en sanos de `val-full`; exceso mediano de ε. **Coste:** 4 brazos × 3 seeds × 75 min = 15 h.
- **Abandono:** ningún brazo mejora ≥ 3 puntos de strict en sanos al control, o el mejor brazo empeora d_CC/d_CP.

### E-L2-4. Diagnóstico de R² del requisito (CPU)
- **Hipótesis:** log ε_ref es casi función de la frontera (R² ~0.9, como en Gil); entonces el cuello de botella está en construir la salida, no en conocer el objetivo.
- **Cambio:** MLP 3×256 de (frontera, N_C) a log ε_ref, partición por frontera; R² en `val-full`.
- **Control:** regresión lineal sobre las cuatro variables de Gil (N_c, n_fp, A, κ_lim).
- **Coste:** minutos. **Abandono:** si R² < 0.5, el requisito aporta información que la frontera no da y hay que revisar cómo se usa en la entrada.

## 7. Lo que no pudimos verificar
- La selección exacta de las 14,496 (solo reconstrucción **[med.]**); si Proxima considera «exposición» a fronteras casi duplicadas de `eval` (no se preguntó).
- Stellaris (`lion2025stellaris`): no se leyó; solo se usa su fila de la Tbl. 6 de CoilStellaration (d_CC 0.51, d_CP 1.05, κ 2.03).
- Los R² por métrica de la red de Gil y Kaptanoglu (solo en la Extended Data Fig. 2) y la comparación exacta frente a CoilStellaration de XCoil (Tbl. 9, leída vía la ficha de L1).
- Pavone et al. y Han et al.: solo resumen e introducción (y el modelo logístico de Pavone en parte); Rodríguez y Sengupta, solo resumen. No sostienen decisiones.
- La discrepancia de ConStellaration entre el texto («RMSE < 0.1 para todas las métricas») y su Tbl. 7 (RMSE 0.581 en una fila) queda sin explicar.

## 8. Apuestas A1–A8

| Apuesta | Efecto de estas fichas |
|---|---|
| A1 | Neutral; el paper pide métricas que vean el campo, y la nuestra ya existe |
| A2 | **Apoyada**: Sec. 3.2 y 4 piden objetivos con el campo generado; CHORD usa un surrogate congelado como pérdida; Padidar lo propone como futuro |
| A3 | Sin evidencia directa; XCoil usa una forma canónica más fuerte y sigue híbrido |
| A4 | **Apoyada con matices**: hay 72,668 fronteras libres y XCoil mezcla vecinas, pero sus requisitos no son alcanzados por una referencia (§4) |
| A5 | Neutral; Padidar la apoya en etapa 1, sin comparación con regresión |
| A6 | Neutral; el paper no la prueba |
| A7 | **Cuestionada como Track A** (vecinos del propio XCoil son dos tercios de sus mejores candidatos); válida como híbrido |
| A8 | Apoyada como híbrido (Sec. 3.4 del paper, 8 pasos LM de XCoil); fuera de Track A |
