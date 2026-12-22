# Difusión condicional para diseñar stellarators (Padidar et al., 2025)

- **Referencia:** M. Padidar, T. Huang, A. Giuliani, M. Spivak, «Diffusion for Fusion: Designing Stellarators with Generative AI», NeurIPS 2025 Workshop AI4Science. arXiv:2511.20445 (v2, 12 dic 2025). Workshop; sin revisión por pares de revista. Clave `padidar2025diffusion`.
- **Nivel de lectura:** texto principal (Sec. 1, 3 y 4) y Apx. B (modelo de difusión); no se leyeron el resto de apéndices ni el código.
- **Apuestas:** apoya A5 (modelos generativos condicionados para mapas inversos no inyectivos; aquí en la etapa 1) y menciona explícitamente la pérdida física con evaluador diferenciable (A2); no toca A1, A3, A6–A8.

## Qué problema resuelve
«Problema inverso abierto»: dadas características deseadas y ∈ R^4 (ι medio, razón de aspecto, n_fp y tipo de simetría), generar una frontera de stellarator con esas propiedades. La función propiedades(x) está bien definida pero no es invertible (varios diseños con las mismas propiedades), de ahí la formulación probabilística x ~ p(x|y) (Sec. 1).

## Cómo lo hace
- **Datos** (Sec. 3): QUASR, >300,000 stellarators QA/QH de vacío; x son 661 coeficientes de Fourier de la superficie más externa (tres series 2D para x, y, z en ángulos de Boozer).
- **Modelo** (Sec. 3 y Apx. B): DDPM condicional estándar; red densa de 4 capas ocultas de 2048 con GELU y cabezas sinusoidales (x → 64, t → 128, y → 128); 200 pasos de difusión con calendario lineal; Adam, lote 4096, 250 épocas, tasa 5×10⁻⁴.
- **Evaluación:** deviación de cuasisimetría J_QS (objetivo < 1 %) y error relativo c_A, c_ι frente a la condición (objetivo < 5 %), tanto con condiciones de entrenamiento («in-sample») como no vistas («out-of-sample», 8 marcadores en la Fig. 2).

## Resultados (con lugar)
- Sec. 3.1, Fig. 3: todos los dispositivos mostrados in-sample tienen < 2.5 % de desviación de cuasisimetría, y los out-of-sample < 6 %.
- Fig. 4 (in-sample): J_QS algo peor que el de QUASR pero cerca del objetivo de 1 %; c_A típicamente < 5 %; ι dentro del 12 % de la condición el 75 % de las veces.
- Resumen: «menos de 5 %» de desviación de cuasisimetría y de las características objetivo; los autores señalan que queda margen hasta el 1 %.

## Qué no se leyó ni se verificó
- Sec. 2 (introducción al diseño de stellarators) y Apx. A (detalle de la evaluación); solo se usaron las cifras del texto principal.
- Código y datos están en Zenodo (ref. 54 del paper); no se descargaron.
- No hay comparación con un baseline determinista (regresión o MLP) en el texto leído, así que la ventaja de difusión sobre regresión no está medida allí.

## Ventajas
Formulación clara del mapa inverso como muestreo; escala cercana a la de nuestro dataset de coilsets en espacio de salida (cientos de coeficientes). Reconocen ruido en los datos: <1 % de puntos afectados por un error de canonicalización y ~8 % duplicados, con reentrenamiento sin cambios en los resultados principales (Sec. 3, nota).

## Desventajas y límites
- Genera **fronteras**, no bobinas; el objetivo de calidad (J_QS, c_A, c_ι) se mide al final, sin entrar en el entrenamiento.
- El evaluador (VMEC) no es diferenciable; por eso no usan pérdida física y lo dejan como futuro (Sec. 4).
- Cuasisimetría ≠ QI y sin restricciones de ingeniería; sin comparación con optimización clásica a igual coste.
- Sin curvas de capacidad ni de tamaño de datos en el texto leído.

## Relación con nuestro proyecto
(Inferencia nuestra.) Sec. 4 propone, sin probarlo, lo que ya hacemos: sustituir un evaluador no diferenciable por uno diferenciable (DESC) para tener «física en la pérdida» y usar sus derivadas para guiar el muestreo. Nosotros tenemos el evaluador en JAX, así que ya estamos donde ellos dicen que habría que llegar. Su elección de generar desde un condicionamiento en vez de una regresión sostiene A5, pero con un coste: muestreo estocástico en inferencia, que da un candidato por pase salvo que se añada selección. Puro si se exporta con un solo muestreo (ruido fijo); no se mide aquí.

## Idea accionable
Relevante solo para A5: comparar, a igual número de parámetros y misma pérdida física, un modelo determinista con K = 4 cabezas y selección por mínimo coste (L4) frente a un DDPM con un solo muestreo. No es un experimento de L2; se deja a la síntesis de L4.
