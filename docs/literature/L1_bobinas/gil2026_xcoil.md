# XCoil: Gauss-Newton con restricciones duras y un modelo ML que predice bobinas (Gil y Kaptanoglu, 2026)

- **Referencia:** P. F. Gil, A. A. Kaptanoglu, «XCoil: Stellarator coil optimization with thousand-fold speedups», 2026. arXiv:2612.20118 (v1, 12 dic 2026). **Preprint de hace seis días, sin revisión por pares conocida.** Clave `gil2026xcoil`.
- **Nivel de lectura:** resumen, Sec. 1–3 (formulación y método), Sec. 4.3–4.3.1 (base de datos y modelo ML), Apéndices B (QI de ConStellaration), E (ablación Fourier), H.6–H.7 (modelo y precisión) y la comparación con CoilStellaration (Tabla 9). No se leyó la parte de optimización estocástica (Sec. 4.2) ni las cifras de aceleración de GPU, y no se verificó nada ejecutando código.
- **Apuestas:** apoya A6 (preacondicionamiento por modo), A4 (más datos por física: aquí 2.04 M conjuntos) y justifica el cuidado con A7/A8; cuestiona A3 (la forma canónica de XCoil es más fuerte que la nuestra y aun así el modelo es híbrido).

## Qué problema resuelve
Las bases de datos de fronteras (QUASR, ConStellaration) pedían diseñar bobinas para cientos de miles de configuraciones. El paper presenta XCoil, un solver para GPU/TPU que impone **todos los límites como restricciones duras** sin pesos por configuración y evita el enlazado de bobinas, y lo usa para construir una base de 2.04 millones de diseños y entrenar un modelo ML.

## Cómo lo hace
- **Formulación** (Sec. 2): curvas de Fourier de orden p = 12 (Ec. 1), n = 3N_c(2p+1) + N_c − 1 variables con corrientes libres y suma fija; objetivo = error de campo escrito como **suma de cuadrados** más dos regularizadores de peso fijo; los límites (longitud, curvatura puntual y media, d_cc, d_cs, torsión, no convexidad, fuerza) en unidades físicas.
- **Solver** (Sec. 3): Lagrangiano aumentado PHR con subproblemas por **Levenberg–Marquardt sobre el modelo Gauss–Newton** y rechazo de pasos que enlazan bobinas (número de enlace de Gauss).
- **Amortiguamiento de Fourier** (Sec. 3.2, Ec. 10): D = diag((1 + o_i)²), con o_i el orden del modo de la variable i; equivale a reescalar y_i = (1 + o_i) x_i. Razón dada: el campo de un ripple de longitud de onda corta decae en una longitud de onda y apenas llega al plasma, mientras que el mismo ripple cambia mucho la curvatura (Sec. 3.2).
- **Reponderación IRLS** (Sec. 3.3): la métrica de calidad es e = ⟨|B_n|⟩/⟨|B|⟩ (media de valor absoluto, Ec. 7), pero la suma de cuadrados «está dominada por los puntos de la frontera con mayor campo normal», de modo que reponderan cada residuo por 1/|r| una vez por iteración externa para acercarse a un minimizador de e.
- **Modelo ML** (Sec. 4.3.1, App. H.6): ocho vecinos más cercanos de los diseños guardados + tres MLP (4 capas × 512; uno predice las bobinas, otro corrige al vecino, el tercero se afina con el error de campo propio) = 11 candidatos; se elige el de menor ε que cumpla distancias y se pulsa con **8 pasos de Levenberg–Marquardt**.

## Resultados (con sección o figura)
- Velocidad: decenas de milisegundos por optimización a pesos fijos; ~1 s por solución completa (resumen; Sec. 1). La base: 161,192 configuraciones QUASR y 32,156 QI de ConStellaration, **una sola salida inicial** por configuración (Sec. 4.3).
- **Amortiguamiento de Fourier frente a continuación** (Sec. 3.4, App. E, 12,000 configuraciones, 4 variantes): el amortiguamiento da la mayor parte de la mejora de ε y **reduce el tiempo de solución a la mitad**; la continuación en orden 4→8→12 baja ε algo más pero tarda más del doble. Entre orden 12 y 16 el ε apenas cambia. En las QI las cuatro variantes dan ε casi idéntico (App. E). Los autores lo leen como acorde con el «escalado espectral exponencial» de Jang, Landreman y Conlin (su Ref. [67], que trata de las fronteras de plasma, no de bobinas); es una técnica emparentada con el `1.2^-q` de nuestros baselines, pero el paper no establece esa relación.
- **Modelo ML** (Tabla 3; test): en casos con diseño guardado factible y de alto rendimiento (52,960), distancias cumplidas en 89 %, todos los límites 77 %, e ≤ 10⁻³ en 38 %, ε mediano 1.4×10⁻³ (XCoil 4.4×10⁻⁴); **el ε es mediana 3.4 veces el del diseño guardado** (H.7), y «lo que menos concuerda»: R² negativo. La geometría se predice bien (R² 0.79–0.98 en longitudes y curvaturas, 0.68 y 0.92 en distancias).
- **ε alcanzable es predecible**: «la red del paper acompañante, entrenada para este fin, predice el error de campo que alcanza una solución con un R² ≈ 0.9» (H.7). El paper acompañante [31] no se leyó.
- **Comparación con CoilStellaration** (App. H; Tabla 9, 2,908 de 4,183 configuraciones compartidas): ningún conjunto de CoilStellaration cumple todos los límites de la scan 5 de XCoil (sus bobinas son más largas, curvadas y espaciadas); en el 62 % de los pares XCoil tiene menor error de campo, pero solo en el 39 % de los casos frente al **mejor** conjunto de CoilStellaration de cada configuración (es decir, en la mayoría de las configuraciones, el mejor conjunto del dataset tiene menor ε); CoilStellaration reporta ~1.3 CPU-h por refinamiento con DESC frente a ~3 s de un chip TPU v5e.
- El modelo «funciona bien solo cerca de las configuraciones que ha visto»: con aspect ratios o N_FP excluidos del entrenamiento falla (H.6).

## Ventajas
- Evidencia fresca y de un grupo independiente de que **ε es la métrica que un modelo ML sin pulido peor aproxima** (x3.4), igual que nuestro hallazgo.
- Una receta de preacondicionamiento barata y documentada (peso (1+o)² por orden), sin continuación.
- Prueba que, con datos suficientes y un pulido de 8 pasos, el enfoque híbrido es práctico.

## Desventajas y límites
- Los resultados de ε son de **su** métrica (media del valor absoluto), no del máximo del benchmark.
- El modelo ML es híbrido (vecinos + LM): no es Track A. No se evalúa un modelo sin pulido en cifras puras; se da el ε de «el modelo completo».
- Datos QUASR (QA/QH) y QI de ConStellaration con otros límites (d_cs ≥ 1.3 m, d_cc ≥ 0.7 m): distribución distinta de la nuestra.
- Preprint reciente; las cifras no se han replicado.

## Relación con nuestro proyecto
(Inferencia nuestra.) (1) El **amortiguamiento de Fourier** (1+o)² es una escala por modo para un optimizador; los baselines del paper usan `1.2^-q` sobre las **salidas** y nuestra receta estandariza cada coeficiente con la desviación medida en el entrenamiento. Son preacondicionamientos distintos (de un solver frente a de una capa final con Adam). (2) La forma canónica del modelo ML (centroide, marco local, coeficientes en ese marco) es más fuerte que nuestro «orden y orientación» y no hay evidencia de que sea decisiva. (3) El hecho de que ε sea el peor ajustado incluso con pulido y con 200,000 diseños confirma que **el problema no es de datos sino de precisión local**.

## Idea accionable
Ninguna directa: la propuesta de cambiar la escala de salida por modo se retiró, porque la receta ya estandariza coeficiente a coeficiente (ver `_sintesis.md`, E2).
