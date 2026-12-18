# Cuasisimetría precisa con bobinas: la longitud manda sobre el error máximo (Wechsung et al., 2022)

- **Referencia:** F. Wechsung, M. Landreman, A. Giuliani, A. Cerfon, G. Stadler, «Precise stellarator quasi-symmetry can be achieved with electromagnetic coils», PNAS 119(13), e2202084119, 2022. doi:10.1073/pnas.2202084119. Clave `wechsung2022precise`. Sin arXiv.
- **Nivel de lectura:** **solo el manuscrito aceptado de 3 páginas** (versión «brief report» en `par.nsf.gov`, compilada el 19 ene 2023, marcada DRAFT), texto completo del cuerpo y de «Materials and Methods»; **no se leyó el material suplementario**, donde está el detalle de las restricciones. Las cifras de aquí son las de ese manuscrito. Es suficiente para lo que se cita, pero no para decisiones de implementación.
- **Apuestas:** apoya A6 (coils más largas = más grados de libertad); cuestiona que el error medio sea el indicador adecuado cuando la métrica es un máximo.

## Qué problema resuelve
Landreman y Paul (2022) hallaron campos de vacío cuasi-axisimétricos de precisión sin precedentes, **sin bobinas**. El paper comprueba si bobinas «ordinarias» (poca curvatura, bien separadas) pueden reproducir esos campos.

## Cómo lo hace
- **Diseño** (Results): 4 bobinas modulares distintas, 16 en total tras aplicar simetrías. Cada bobina es una serie de Fourier **truncada en orden 16** (Methods) con SIMSOPT; 399 parámetros para las bobinas (el paper da la cifra; inferimos 4 × 99 de las curvas más 3 corrientes libres).
- **Objetivo** (Methods, Ec. 1): f_B = ∫_S (B·n/|B|)² ds, **flujo cuadrático medio normalizado**, es decir, el mismo de FOCUS.
- **Restricciones** (Methods): κ_max ≤ 5 m⁻¹, curvatura cuadrática media ≤ 5 m⁻², distancia entre bobinas ≥ 0.1 m (con R medio = 1 m), y longitud total L_max ∈ {18, 20, 22, 24} m. El detalle de cómo se imponen está en el suplemento (no leído).
- **Optimizador** (Methods): L-BFGS-B con gradientes analíticos; problema «altamente no convexo». Para evitar mínimos locales, **8 arranques distintos y se elige el de menor objetivo**. Unos 30 minutos por problema en 8 núcleos de una Xeon Platinum 8268.

## Resultados (con sección o figura)
- **La longitud manda**: con las bobinas más cortas, el B·n/|B| relativo sobre la superficie llega a **3.3×10⁻³** (valor máximo, Fig. 1, Results); con L = 24 m («QA[24]») baja a **1.6×10⁻⁴** como máximo. La estructura del error para las bobinas cortas es «oscilatoria», debida a la naturaleza discreta de las bobinas y a su cercanía a la superficie; longitudes mayores permiten más distancia, menos efecto discreto y mejor aproximación (Results).
- Con L = 24 m, la desviación de la cuasisimetría es del orden del campo terrestre para 1 T de campo medio (Fig. 2-I); las pérdidas de alfas a 0.2 s son 0.04 % para QA+Well[24]; el rendimiento es «solo ligeramente peor» con 22 m y malo con 18 m (Fig. 2-II).
- Superficies magnéticas bien anidadas se extienden **muy por fuera** de la frontera objetivo (Fig. 1, Poincaré).

- Umbral de referencia (Fig. 2-I): 50 μT, la intensidad del campo terrestre, comparada con las amplitudes de los modos de |B| que rompen la cuasisimetría, con campo medio escalado a 1 T.
- Transporte colisional (Results): ε_eff^{3/2} < 2×10⁻⁷ para L_max = 22 y 24 m, y < 6×10⁻⁸ para QA[24]; el paper lo compara con ~10⁻³ de W7-X.
- Reproducibilidad: el código de optimización es público (repositorio indicado en Methods); no se ha ejecutado aquí.
## Ventajas
- Muestra con un caso exigente que, con restricciones de ingeniería razonables, el error de campo se puede llevar a ~10⁻⁴ en máximo y que **la longitud total es la palanca principal**.
- Reporta el **máximo** de B·n/|B| (no solo la media), aunque no lo optimiza.

## Desventajas y límites
- Un solo tipo de campo (dos configuraciones QA de vacío), 16 bobinas, 4 por medio periodo. No hay QI ni N_FP variable.
- El texto no dice cuánto vale el cociente máximo/media de B·n; solo da el máximo.
- Los arranques (8) se escogen «mejor del objetivo», lo que evita mínimos locales a costa de coste ×8; el paper no cuantifica la dispersión entre arranques (esa evidencia está en Giuliani 2024, que cita este trabajo).
- El suplemento, que no leímos, contiene el detalle de la implementación.

- Qué no dice el manuscrito: no da la dispersión entre los 8 arranques, ni cuánto cuesta cada restricción en ε, ni la rejilla de la superficie donde evalúa B·n/|B|.

## Relación con nuestro proyecto
(Inferencia nuestra.) Tres puntos. (1) **Escala de ε**: los ε_max del paper (10⁻⁴–10⁻³) son uno o dos órdenes menores que los del benchmark: en nuestras filas de evaluación sanas, el ε_max de referencia tiene mediana ≈ 3.5 % y el ε_mean ≈ 0.4 % (cálculo propio, `_sintesis.md`). El benchmark no pide precisión de física fina, sino reproducir el optimizador DESC con tolerancia ~2 %. (2) **Longitud como palanca**: coherente con que, en el dataset, los coilsets con ε bajo sean más largos (ρ de Spearman ≈ −0.41 entre ε_max y longitud media normalizada, cálculo propio sobre filas sanas); una red puede aprender «más longitud ↔ menos ε» pero no puede aumentarla sin chocar con d_CC y κ. (3) El procedimiento de **8 arranques** es el antecedente de A5 (multi-hipótesis con selector): los autores resuelven la multimodalidad con ×8 de coste y selección por objetivo. Modelo puro: sí (solo informa el diseño).

## Idea accionable
Para A5: entrenar K = 4–8 cabezas con pérdida de «mejor de K» (min sobre cabezas del objetivo físico) con los mismos parámetros totales que la red base, y un selector sin física (clasificador entrenado con la etiqueta de qué cabeza cumple), y comparar con una sola cabeza en sanos. El control es una red de K× la anchura. Se abandona si el strict en sanos no sube ≥ 3 puntos o si el selector acierta < 60 % de las veces que alguna cabeza cumple.
