# Mínimos múltiples en el diseño de bobinas y la base QUASR (Giuliani, 2024)

- **Referencia:** A. Giuliani, «Direct stellarator coil design using global optimization: application to a comprehensive exploration of quasi-axisymmetric devices», Journal of Plasma Physics, 2024 (versión v2, abr 2024). arXiv:2310.19097. Clave `giuliani2024direct`.
- **Nivel de lectura:** resumen, Sec. 1, 2.1, 2.2 (parámetros de cajas, Ec. 2.5 y siguientes), 4.2 y Sec. 5 (QUASR, limitaciones); no se leyó el detalle de las fases I–III (Ecs. 2.1–2.4, 3, 4.1) ni los estudios de compromiso de la Sec. 5.2 en adelante. Texto extraído de un PDF con capas duplicadas (algunas frases están repetidas o cortadas).
- **Apuestas:** apoya A5 (multimodalidad real y estructurada); cuestiona A3 (canonicalizar) en parte, porque la base QUASR documenta soluciones equivalentes por simetría; da pie a un cambio de parametrización (posiciones en lugar de coeficientes).

## Qué problema resuelve
Muchos problemas de diseño de bobinas tienen **múltiples mínimos locales** con desempeño muy distinto (Introducción, citando a Zhu 2017 y Miner 2001; con «gran variabilidad» según Wechsung et al. 2022). Resolver una vez con un método local puede dejar mejores óptimos sin encontrar. El paper propone un esquema global-a-local y construye una base de datos.

## Cómo lo hace
- **Tres fases locales** tras una exploración global: (I) bobinas con superficies anidadas cerca del eje por expansión cercana al eje, (II) ampliación a un volumen toroidal, (III) pulido para cuasisimetría precisa.
- **Globalización ingenua** (Sec. 2.1): perturbar los coeficientes de Fourier de bobinas planas con ruido normal y repetir (16 resoluciones por longitud).
- **TuRBO** (Sec. 2.2): optimización bayesiana por regiones de confianza. El problema es que los coeficientes de Fourier no tienen cotas naturales; la propuesta clave es **cambiar los grados de libertad de coeficientes a posiciones espaciales** («anclajes» (r_i, θ_i, z_i) en cajas, relacionados con los coeficientes por la transformada discreta de Fourier) y **reordenar los anclajes en sentido antihorario** para evitar bobinas enredadas (Fig. 3).
- Restricciones: corrientes −1 ≤ μ0 I ≤ 1; cotas de curvatura κ_max y curvatura cuadrática media; longitud objetivo; penalizaciones cuadráticas con peso creciente hasta 0.1 % de precisión (Sec. 2.1, Ec. 2.1).

## Resultados (con sección o figura)
- Globalización ingenua (Sec. 2.1, Fig. 2): **la calidad del mínimo depende mucho** de la desviación del ruido (el mejor valor fue 0.01 m), del número de modos perturbados, y «no hay forma de saber a priori» si sirve en otro diseño. Hay un caso atípico a unos 50 m con error de cuasisimetría en el eje notablemente menor, indicio de ramas de solución que el método ingenuo no encuentra. El problema de mínimos múltiples **crece con la longitud** (más formas intrincadas de colocar las bobinas).
- TuRBO encuentra dispositivos mejores que el método ingenuo en la fase I (Sec. 2.4, Fig. 5), pero esa ventaja **no se traslada** de forma clara a la cuasisimetría en volumen tras la fase III (Fig. 8); hubo muchos más dispositivos con bobinas cortas, con mayor dispersión (Sec. 4.2).
- Se admite que alguna rama de soluciones se perdió también con TuRBO (Sec. 2.4), «lo que ilustra la dificultad de hallar mínimos globales».
- En las fases II y III se sube el número de armónicos de las bobinas a N_f,c = 16 «porque usar muy pocos modos limita la cuasisimetría alcanzable» (Sec. 4.2).
- **Base QUASR** (Sec. 5, resumen): unos 200,000 conjuntos de bobinas para dispositivos cuasi-axisimétricos de vacío (el paper de Kappel et al. 2026 habla de más de 300,000 en la versión actual). Limitaciones declaradas: solo campos sin rotacional y con simetría estelarator; puede haber **dispositivos duplicados**: un mínimo local da otro visualmente distinto al reflejarlo respecto al plano XY, o al rotarlo medio periodo; y los mínimos están en «valles traicioneros» donde, tras unas miles de iteraciones, el progreso se frena, sobre todo con bobinas largas (Sec. 5).

- La base y su contenido (Sec. 5): se estudian el compromiso entre longitud total de bobina, número de bobinas por medio periodo, número de periodos, razón de aspecto y transformada rotacional objetivo frente a la calidad de la cuasisimetría; solo se hojeó, no se verificó.
- Los anclajes se muestrean en una caja por bobina y se reindexan en sentido antihorario; el paper solo los usa dentro de TuRBO y no estudia si la misma parametrización ayuda a un optimizador local.
- Relación con el coste: el paper dice que el enfoque podría no estar sobre el frente de Pareto y no ser el más eficiente; propone continuación como alternativa (citando a Bindel et al., no leído).
## Ventajas
- Cuantifica, aunque sea cualitativamente, que **la multimodalidad crece con la libertad geométrica** (longitud).
- Una parametrización con cotas físicas (posición de anclajes) es útil para cualquier método que necesite un prior acotado.
- Datos abiertos (QUASR) de solo-vacío con muchas bobinas.

## Desventajas y límites
- Objetivo de **cuasisimetría**, no de B·n sobre una frontera dada, y solo QA. No es el problema del benchmark; QUASR no sirve como datos de entrenamiento de un modelo de B·n sobre QI.
- El coste de globalizar es alto y el beneficio posterior parcial (Fig. 8).
- No dice cómo se reparten los mínimos entre ramas, ni cuántas ramas hay.

## Relación con nuestro proyecto
(Inferencia nuestra.) (1) Confirma que el hecho (c) nuestro (0.59 a de separación entre soluciones válidas con requisitos casi iguales) no es un accidente del dataset: es un rasgo del problema, y que **la multimodalidad crece con la longitud de bobina**. (2) Las **simetrías gratuitas** (reflexión, rotación de medio periodo) de QUASR son análogas a lo que ya canonicalizamos (orden y orientación); si el dataset de DESC no las contiene, la red no las necesita. (3) La parametrización por **posiciones** podría ayudar a una red a imponer cotas (las bobinas deben estar dentro de un anillo alrededor de la frontera), sin añadir física al grafo: es un cambio de salida (DFT fija, exportable a ONNX como una multiplicación lineal). Modelo puro. Hay que tener cuidado: sustituir los coeficientes por posiciones no cambia el espacio de soluciones, solo el condicionamiento.

## Idea accionable
Cambiar la capa de salida de «coeficientes de Fourier escalados» a «N_p = 2N+1 puntos de muestreo equiespaciados de la curva» + DFT fija (lineal, sin parámetros), a igual número de parámetros, y comparar. Control: la receta actual. Métrica: strict y S en sanos; el coste son 3 seeds × ~75 min de T4. Se descarta si la diferencia está dentro de ±3 puntos de strict.
