# REGCOIL: potencial de corriente regularizado (Landreman, 2017), con NESCOIL (Merkel, 1987) como antecedente

- **Referencia:** M. Landreman, «An improved current potential method for fast computation of stellarator coil shapes», Nuclear Fusion 57, 046003, 2017. arXiv:1609.04378 (v2), doi:10.1088/1741-4326/aa57d4. Clave `landreman2017regcoil`. NESCOIL: P. Merkel, Nucl. Fusion 27, 867, 1987, doi:10.1088/0029-5515/27/5/018, clave `merkel1987nescoil`.
- **Nivel de lectura:** REGCOIL, texto completo menos el Apéndice A (ecuaciones explícitas) y las figuras 3–5, que solo se hojearon. **NESCOIL (Merkel) NO se pudo leer** (de pago, sin arXiv): todo lo que se dice de él viene de la descripción de Landreman (Sec. I y III A) y de Panici et al. 2025 (Sec. 5). Esa parte no sostiene decisiones.
- **Apuestas:** apoya A6 (parametrización con sesgo físico), A2 (el objetivo con regularizador de distancia es el mismo compromiso que nuestros márgenes); cuestiona la idea de que el máximo de |B·n| sea fácil de controlar solo con una pérdida cuadrática media.

## Qué problema resuelve
Dada una frontera de plasma objetivo, encontrar corrientes externas que anulen B·n sobre ella. Landreman parte de que el problema es **mal puesto** (Sec. II, Fig. 1): se puede añadir a cualquier bobina un tramo de ida y vuelta de tamaño O(1) y el campo en el plasma casi no cambia (los campos se cancelan en Biot–Savart y decaen con la distancia). Sin un criterio adicional no hay solución única. Compara tres regularizaciones sobre una superficie de bobinado dada.

## Cómo lo hace
- **Superficie de bobinado y potencial de corriente** (Sec. I y III A): las corrientes viven en una superficie fija desplazada de la frontera; K = n × ∇Φ, con Φ = Φ_sv + G ζ/2π + I θ/2π, y Φ_sv una serie de Fourier doble (24–144 incógnitas típicas; |m|,|n| ≤ N_F con N_F entre 3 y 8 en NESCOIL).
- **NESCOIL**: minimiza χ²_B = ∫ B_normal² dA (flujo cuadrático absoluto, no normalizado por |B|). Es un mínimo cuadrados **lineal y convexo**: un solo sistema lineal, sin mínimos locales. Regulariza solo truncando el desarrollo de Fourier.
- **TSVD**: pseudoinversa truncada por valores singulares.
- **REGCOIL**: añade Tikhonov con una cantidad física, χ²_K = ∫ K² dA (corriente superficial al cuadrado, que mide el inverso de la distancia entre bobinas): min χ²_B + λ χ²_K (Ec. 8). Sigue siendo lineal y convexo, y λ es continuo.
- Las bobinas discretas se obtienen cortando contornos de Φ (el corte se detalla en Panici et al. 2025).

## Resultados (con sección o figura)
- Para NCSX y W7-X, REGCOIL **domina** a NESCOIL y TSVD en el plano (χ²_B, χ²_K) (Fig. 7a–b). Por convexidad esto es una garantía para las magnitudes cuadráticas medias, no una casualidad.
- También domina en los **máximos** de |B_normal| y de K (Fig. 7c–d), aunque no los optimiza. El texto lo dice expresamente: no hay razón fundamental, es un hecho empírico (Sec. V). Hay unos pocos puntos de TSVD de NCSX con regularización muy baja que no cumplen esto.
- NESCOIL diverge al subir la resolución N_F; REGCOIL converge, con N_F ≈ 12 suficiente en la rama útil de la curva (Fig. 6, Sec. IV). El regulador «de corriente» elimina además la dependencia de la parametrización angular (Sec. VII, Fig. 10).
- Reconstrucción con 50 bobinas de W7-X (Sec. VI, Fig. 8): distancia mínima entre dos bobinas 0.280 m (REGCOIL) frente a 0.233 (NESCOIL) y 0.174 (TSVD).
- La curva en L para elegir λ **no sirve** aquí (Sec. V): la regularización razonable está en la parte vertical de la L; propone fijar λ por un límite de ingeniería (p. ej. K máxima).
- Observación de Sec. V sobre TSVD, citando a Landreman y Boozer 2016 (su Ref. [16], ficha `landreman2016_eficiencia.md`): el SVD **no ordena de mayor a menor escala**, porque B_n depende del **gradiente** de Φ y el gradiente amplifica las estructuras pequeñas. Los valores singulares grandes son las estructuras finas de Φ, que producen campo local de forma eficiente pero no llegan lejos.

## Ventajas
- Convexo: solución única, sin arranques (Sec. III A y C); rápido (segundos).
- Regularizador físico (distancia entre bobinas), no de coordenadas.
- Da una familia de soluciones indexada por λ, es decir, una **curva de Pareto B_n frente a complejidad** (Sec. II y V).

## Desventajas y límites
- No admite directamente restricciones como curvatura máxima, distancia mínima entre bobinas o B en las bobinas (Sec. I y III C); eso exige un optimizador no lineal con mínimos locales.
- Las bobinas se obtienen cortando el potencial: hay error de discretización (número finito de contornos, corriente igual en todos), tratado en Panici et al. 2025.
- Pesos uniformes sobre B_n: no se pondera por la sensibilidad del plasma (lo dice el propio texto en Sec. I). Resultados solo para NCSX y W7-X.
- No dice nada de aprendizaje, ni de cómo se distribuye el error sobre la superficie más allá de media y máximo.

## Relación con nuestro proyecto
(Inferencia nuestra.) El dataset usa REGCOIL como arranque de DESC, y el resultado ya medido (el arranque aprendido supera al de REGCOIL hasta 300 iteraciones) es coherente con que las soluciones de REGCOIL tengan las bobinas «demasiado cerca del plasma y bien separadas»: es el extremo de una familia indexada por λ. Lo que más nos sirve es la **estructura de la familia**: para una frontera y una distancia dada, existe una curva (χ²_B, χ²_K) con frontera de Pareto convexa, y los objetivos del benchmark (d_CC, d_CP, ε) son tres puntos de una hiperfrontera análoga. Un objetivo auxiliar «ε alcanzable por REGCOIL a esta distancia» es un número que la red podría aprender barato (los `regcoil_metrics` están en el dataset). No es exportable como física al grafo: sería una cabeza auxiliar solo de entrenamiento. Modelo puro.

## Idea accionable
Añadir una cabeza auxiliar que prediga log ε_max y log ε_mean de REGCOIL (columnas `regcoil_metrics/normalized_field_error/*` ya en el subset `results`) y compararla, a igual número de parámetros, con la receta sin ella; mirar ε en objetivos sanos. Se descartaría si el strict en sanos no sube más de 3 puntos con 3 seeds (resolución de nuestro diseño), o si la cabeza auxiliar no es predecible (R² bajo en validación, lo que indicaría que REGCOIL depende de detalles que la frontera no contiene).
