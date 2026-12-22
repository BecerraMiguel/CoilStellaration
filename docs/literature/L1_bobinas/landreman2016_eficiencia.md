# Eficiencia de los campos magnéticos: valores singulares de la distancia (Landreman y Boozer, 2016)

- **Referencia:** M. Landreman, A. H. Boozer, «Efficient magnetic fields for supporting toroidal plasmas», Physics of Plasmas 23, 032506, 2016 (revista según la bibliografía de Landreman 2017). arXiv:1601.05741 (v2). Clave `landreman2016efficient`.
- **Nivel de lectura:** introducción, Sec. III–V (teoría y caso cilíndrico, ecs. 29–38), Sec. VII (W7-X, figs. 14–19), Sec. VIII (unicidad) y conclusiones. Las secciones del divertor tokamak (Sec. VI) y los apéndices solo se hojearon; la Ec. 30 (matriz de transferencia con n ≠ 0) no se transcribió.
- **Apuestas:** apoya A6 (sesgo físico: qué modos de B·n son baratos) y la idea de un objetivo auxiliar sin física en el grafo; no toca A1–A5, A7–A8.

## Qué problema resuelve
Cuantificar qué tan **difícil** es sostener una forma de plasma con bobinas lejanas. Define dos operadores lineales y mide la dificultad con su SVD, en lugar de usar el ancho espectral o la curvatura de la frontera, que fallan como medida (Sec. I: un divertor con esquina afilada es fácil de producir).

## Cómo lo hace
- **Operador de transferencia** (Ec. 1): B_n sobre una superficie de control lejana → B_n sobre el plasma (solución de Laplace con condición de Neumann). Adimensional.
- **Operador de inductancia** (Ec. 2): potencial de corriente sobre la superficie de control → B_n sobre el plasma. Es el operador de NESCOIL/REGCOIL.
- **SVD**: cada par de vectores singulares es una distribución de B_n «ordenada por eficiencia». Con B_n^fix (el campo de las corrientes fijas, p. ej. el toroidal, y el del plasma) definen dos secuencias (Sec. I, Sec. III):
  - **secuencia de eficiencia** S_e = Uᵀ [B_n^pl + B_n^fix]: proyección del B_n que hay que cancelar sobre los vectores singulares izquierdos. Es casi independiente de la superficie de control porque esta cambia sobre todo los valores singulares, no U.
  - **secuencia de factibilidad** S_f = Σ⁻¹ S_e: amplitud necesaria en la superficie de control. Si decrece, la forma es factible con bobinas en esa superficie; si crece, hacen falta infinitos modos.

## Resultados (con sección o figura)
- **Caso cilíndrico, matriz de transferencia** (Sec. V, Ec. 31): σ_{m,0} = (a_P/a_C)^m, y para n por debajo de la razón de aspecto σ_{m,n} ≈ (a_P/a_C)^m (m ≥ 1) y (a_P/a_C)² (m = 0). **Decaimiento exponencial en el número poloidal m con la razón entre radios**; con a_P/a_C → 1 los valores singulares tienden a 1.
- Los modos m = 0 (variación solo toroidal) son menos eficientes que los m = 1 y comparables a los m = 2 (Sec. V), porque σ_{0,n} ≈ (a_P/a_C)² no depende de la longitud de onda.
- **Operador de inductancia** (Ecs. 36–37): σ_{m,0} = 2π² m μ0 R (a_P/a_C)^m; para m = 0, σ_{0,n} ≈ 2π² n² μ0 a_P²/R: crece como n². El operador de inductancia favorece longitudes de onda **cortas** a bajo n, porque B_n se genera por el gradiente de Φ (Sec. V, también en la Introducción).
- Un resultado práctico (Ec. 38): relación entre el n_0 y el m_0 que se controlan con igual eficiencia; verificado contra cálculo toroidal completo (Figs. 3–5) con acuerdo «muy bueno» incluso a razón de aspecto realista.
- **W7-X** (Sec. VII, Figs. 14–19): los valores singulares decrecen **aproximadamente de forma exponencial**, más rápido para la superficie de control más lejana (Fig. 14c). Con la superficie real de las bobinas, la secuencia de factibilidad (Fig. 19c–d) queda «casi plana y muy ligeramente decreciente»: las bobinas están justo en el límite de lo controlable; con la superficie expandida la secuencia **crece**. Los autores lo leen como consistente con que los diseñadores empujaron las bobinas lo más lejos posible.
- Los vectores singulares izquierdos y derechos tienen frecuencias espaciales crecientes con el índice (Figs. 15–18).

## Ventajas
- Coordenadas-independiente cuando se formula bien (Sec. VIII: demuestran y comprueban numéricamente que el SVD no depende de las funciones base ni de los ángulos).
- Da una **herramienta barata y lineal** (solo geometría de la frontera y de la superficie de control) para decir qué modos de B_n son alcanzables a una distancia dada.

## Desventajas y límites
- Superficie de control **uniforme** o dada; no hay N_C finito, ni bobinas discretas, ni ripple entre bobinas. Es un modelo de potencial de corriente continuo.
- Las expresiones analíticas son para geometría cilíndrica/toroidal circular; el caso real (W7-X) solo se estudia numéricamente.
- No hay una medida del **máximo** de B_n; las secuencias son normas L2 por modo.
- No se aborda el aprendizaje ni el costo en una red.

## Relación con nuestro proyecto
(Inferencia nuestra, no del paper.) Da el marco para tres preguntas del encargo:
1. **Estructura del operador**: los valores singulares decaen como (a_P/a_C)^m, es decir, exponencialmente en m y con la distancia relativa d_CP/a. Para el benchmark (d_CP/a en [0.5, 1.0], a_P/a_C = a/(a + d) ≈ 0.5–0.67), esto implica que los modos de B_n con m alto (≥ 4–5, y los asociados a N_C finito) se atenúan fuertemente al viajar de la bobina al plasma. Lo contrario también vale: **un error de la red en esos modos altos de la bobina casi no se ve en ε, pero sí en la curvatura**.
2. **Cota física**: la secuencia de factibilidad indica un límite de lo que se puede anular a una distancia; la frontera «impone» un ε mínimo a cada d_CP.
3. **Característica barata como objetivo auxiliar**: para un vacío con corriente de plasma cero, B_n que deben cancelar las bobinas de forma = −B_n^fix, y B_n^fix del campo toroidal axisimétrico ∝ 1/R es una **función explícita de la geometría de la frontera** (normal y R), sin Biot–Savart. Es una hipótesis nuestra que su espectro (m, n) explique parte del ε alcanzable; hay que verificar en los datos (ver `_sintesis.md`). No es exportable como física al grafo si se calcula en inferencia; como cabeza auxiliar solo de entrenamiento no lo es. Modelo puro en este último caso.

## Idea accionable
Calcular offline, por frontera, la proyección de B_n^fix(1/R) sobre los modos de Fourier (m, n) de la frontera y correlacionarla con log ε_mean de la referencia en el train (no en eval) con un modelo lineal. Si R² (validación por frontera) < 0.2 sobre sanos, se descarta la idea de usarlo como cabeza auxiliar. Si el R² es alto, se usa como objetivo auxiliar con 3 seeds.
