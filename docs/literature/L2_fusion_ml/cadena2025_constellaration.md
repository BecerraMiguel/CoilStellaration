# ConStellaration: fronteras QI y surrogates de métricas (Cadena et al., 2025)

- **Referencia:** S. A. Cadena, A. Merlo, E. Laude, A. Bauer, A. Agrawal, M. Pascu, M. Savtchouk, E. Guiraud, L. Bonauer, S. Hudson, M. Kaiser, «ConStellaration: A dataset of QI-like stellarator plasma boundaries and optimization benchmarks», NeurIPS 2025, Datasets and Benchmarks. arXiv:2506.19583 (v2, 26 nov 2025). Clave `cadena2025constellaration`.
- **Nivel de lectura:** resumen, Sec. 1–2 (dataset), Sec. 5–6 (generativo y discusión), Apx. A.3–A.4 (generación y predictibilidad) y la lista de comprobación de licencias. Las Sec. 3–4 (benchmarks de optimización) solo se ojearon en sus tablas (Tbl. 4–5); no sostienen nada de esta ficha.
- **Apuestas:** apoya A4 (más entradas sin etiqueta de una fuente pública y MIT) y la idea de pérdida física con fronteras sin coilset; poco sobre A1–A3 y A5–A8.

## Qué problema resuelve
Falta de datos estandarizados para diseño de stellarators QI en la etapa 1 (frontera + equilibrio MHD ideal). Entrega ~158,000 fronteras con equilibrio y métricas, tres problemas de optimización con baselines clásicos y una demostración de generación sin consultar el oráculo (Resumen, Sec. 1).

## Cómo lo hace
- **Generación** (Sec. 2, «Results», Apx. A.3): 100k conjuntos de objetivos QI; frontera inicial por un heurístico o por expansión de casi-eje (30k y 49k candidatas); DESC aplicado dos veces por objetivo (88k más) y 15k objetivos optimizados con VMEC++ desde elipses rotadas. Total ~182k candidatas; **158k evaluadas sin error** con el modelo directo de alta fidelidad. Por N_FP = 1, 2, 3, 4, 5: 15k, 20k, 68k, 27k, 28k. DESC tarda ~3 min por ejecución (32 vCPU) y VMEC++ ~1 h.
- **Predictibilidad en dominio** (Sec. 2, Apx. A.4, Tbl. 7): conjunto de 10 MLP (3 capas de 256, tanh) que mapea coeficientes de frontera a métricas; entrenado con ~23k puntos de N_FP = 3 de los métodos DESC/VMEC (tras recortar colas del 0.05 %) y 20 % de test.
- **Generativo sin oráculo** (Sec. 5, Apx. A.6): PCA → clasificadores Random Forest de factibilidad → GMM como prior → MCMC adaptativo.

## Resultados (con lugar)
- Tbl. 7 (test, MLP de métricas): R² entre 0.974 (razón de espejo en el eje) y 0.998 (vacuum well); `log10 qi`: R² = 0.982, RMSE = 0.051, NRMSE = 0.134; mínima longitud de gradiente: R² = 0.990. El texto (Sec. 2) resume «R² > 0.97 y RMSE < 0.1 para todas las métricas»; la fila `aspect_ratio_over_edge_rotational_transform` muestra RMSE = 0.581, así que el «< 0.1» no coincide literalmente con la tabla (las unidades del RMSE no se indican; inferencia nuestra).
- Sec. 5, Fig. 8: en los problemas relajados solo hay 41 y 52 puntos factibles de ~160k; el muestreador propone puntos validados con VMEC++.
- Apx. A.4: los autores avisan de que estos surrogates extrapolan mal fuera de la distribución de entrenamiento y sugieren incertidumbre calibrada, aprendizaje activo y estrategias con física.
- Licencia: MIT para dataset y código (lista de comprobación del paper).

## Detalles útiles para decidir
- **Qué hay en cada fila:** coeficientes de frontera, equilibrio VMEC++ (`misc.vmecpp_wout_id`) y DESC en tablas aparte, métricas de frontera (`metrics.qi`, `metrics.aspect_ratio`, `metrics.max_elongation`, `metrics.minimum_normalized_magnetic_gradient_scale_length`, ι de borde sobre N_FP), indicadores de error por etapa (`misc.has_*_error`) y los ajustes del método de generación (columnas `desc_/vmec_/qp_init_/nae_init_..._settings.id`). Es lo que usa CoilStellaration para filtrar (Apx. C).
- **Reparto por métodos en nuestra copia local (182,222 filas):** DESC 87,728; nae_init 48,851; qp_init 29,886; VMEC 15,757. Solo DESC y VMEC pasan el filtro F2 de CoilStellaration (Apx. C.1): 97,847 filas con 0 errores.
- **Recuento con y sin error:** el «158k sin error» del paper (Sec. 2) coincide con nuestro conteo de filas sin ningún indicador de error: 158,685.
- **Equilibrios DESC:** la tabla `desc_equilibrium` de nuestra copia tiene 150,357 filas, una por frontera; de las 87,164 candidatas F1–F6, 81,937 tienen equilibrio DESC y 5,227 no. Es relevante porque el evaluador de CoilStellaration puntúa sobre el equilibrio DESC de cada instancia: una frontera sin coilset de referencia no lo necesita para una pérdida física propia, pero sí para evaluarla con el evaluador oficial.
- **Otras fuentes de entradas sin coilset** (no leídas a fondo): QUASR (`giuliani2025quasr`; cuasisimétricas QA/QH, otra familia) y las 32,156 QI de ConStellaration que usan XCoil y su paper acompañante (`gil2026xcoil`, `gil2026predetermined`).

## Ventajas
Fuente pública y con licencia abierta de ~158k fronteras (cada una con Fourier de la frontera, equilibrios VMEC++ y DESC y métricas). Aporta la evidencia de que métricas de frontera son «fácilmente aprendibles en dominio» (R² > 0.97) con MLP pequeños, y de que aun así los surrogates fallan fuera del dominio.

## Desventajas y límites
- Los autores lo declaran (Sec. 6): el grado de QI está limitado por el presupuesto finito de optimización; el dataset son solo fronteras, sin bobinas ni otros sistemas.
- Se optimizan los mismos objetivos con varios métodos e inicializaciones (Sec. 2, Fig. 5), de modo que pueden existir fronteras muy parecidas con identificadores distintos; una partición por hash de identificador no las separa. No lo medimos aquí (inferencia nuestra).
- Surrogates de métricas de frontera, no de campos de bobinas; no dicen nada de coilsets.

## Relación con nuestro proyecto
(Inferencia nuestra.) El paper de CoilStellaration solo usa 14,496 de las ~158k. En nuestra copia local filtrada con las reglas de CoilStellaration (F1–F6) hay 87,164 candidatas, de las cuales 72,668 no están en ningún split de CoilStellaration. Para una pérdida física no hace falta coilset: basta frontera, requisitos y N_C (ver `ewers2026_coilstellaration.md` para cifras por N_FP y para lo que sí dice la regla sobre exposición al `eval`). El riesgo que señala Sec. 6/Apx. A.4 es la extrapolación: esas fronteras no usadas no tienen por qué parecerse a las de `eval` (las usadas incluyen más N_FP = 3 y más VMEC).

## Idea accionable
Medir la distancia en coeficientes de frontera de las 72,668 sin usar a las 13,785 de entrenamiento y a las 711 de `eval` (vecino más cercano en espacio de coeficientes escalados), y entrenar solo con las que quedan dentro del percentil 95 de la distancia de las de entrenamiento a sus vecinas. Control: misma receta con fronteras mezcladas (50 %, lo que ya hacemos). Resultado que lo descartaría: ninguna ganancia de strict en sanos con las nuevas.
