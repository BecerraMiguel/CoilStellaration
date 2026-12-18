# Surrogate neuronal de VMEC para W7-X (Merlo et al., 2021)

- **Referencia:** A. Merlo, D. Böckenhoff, J. Schilling, U. Höfel, S. Kwak, J. Svensson, A. Pavone, S. A. Lazerson, T. Sunn Pedersen y el equipo W7-X, «Proof of concept of a fast surrogate model of the VMEC code via neural networks in Wendelstein 7-X scenarios», Nuclear Fusion 61 (2021). arXiv:2105.08467 (v2, 10 ago 2021, manuscrito aceptado). Clave `merlo2021vmec`.
- **Nivel de lectura:** resumen, introducción, Sec. 2 (datos y arquitecturas, parcial), Tbl. 4 y Sec. 3–4 (resultados y discusión). No se leyeron los apéndices de hiperparámetros (Tbl. 5–10).
- **Apuestas:** contexto (surrogate de una etapa de diseño de stellarators con redes); apoya la lectura de que redes pequeñas bastan con ~10⁴ muestras en dominio y de que la precisión depende de la tarea (A6 en sentido amplio: arquitectura adecuada a la salida). No toca A1–A5, A7–A8.

## Qué problema resuelve
VMEC tarda hasta ~10 min por equilibrio incluso en un clúster; eso impide uso en línea o en bucles bayesianos. Sustituye el cálculo por una red que da ι, superficies de flujo y |B| en milisegundos (resumen).

## Cómo lo hace
- **Datos** (Sec. 2.2): dos conjuntos de VMEC: D_config (amplio rango de configuraciones de vacío de W7-X) y D_β (distribución de perfiles de presión y corriente a configuración fija; ⟨β⟩ hasta 5 %), generados con la herramienta Minerva.
- **Tareas:** ι (config-iota, β-iota), superficies de flujo (config-surfaces, β-surfaces) y |B| (config-B, β-B).
- **Arquitecturas** (Sec. 2.3): MLP (FF-FC) para ι; para las salidas espaciales se exploran también redes convolucionales 3D con capas transpuestas, y la búsqueda bayesiana de hiperparámetros las prefiere a las densas (resumen; el detalle de qué tarea usa cuál está en las Tbl. 5–10, no leídas). Pérdida MSE; partición 70/10/20 en la búsqueda; validación cruzada para cuantificar el error.

## Resultados (Tbl. 4)
| Tarea | NRMSE (%) | Parámetros | Inferencia (ms, CPU, lote 1) | Entrenamiento (s) |
|---|---|---|---|---|
| config-iota | 1.51 ± 0.19 | 3,436 | 4.25 | 145 |
| β-iota | 4.77 ± 0.50 | 14,276 | 5.51 | 371 |
| config-surfaces | 14.17 ± 0.37 | 244,989 | 5.93 | 900 |
| β-surfaces | 19.16 ± 0.67 | 1,607,535 | 14.7 | 1,310 |
| config-B | 3.39 ± 0.27 | 316,193 | 7.23 | 820 |
| β-B | 9.87 ± 0.35 | 541,921 | 8.7 | 329 |

El NRMSE es el RMSE dividido por la dispersión de los datos (resumen: «de 1 % a 20 %»). Aceleración de hasta seis órdenes de magnitud respecto a VMEC (Sec. 1).

## Ventajas
Prueba de concepto de un surrogate neuronal de VMEC (A. Merlo, hoy en Proxima, es el primer autor): redes de tamaño moderado, sin física en la pérdida, que alcanzan 1–5 % de NRMSE en las magnitudes más suaves. La hiperbúsqueda no sobreajustó los datos de validación: el NRMSE de la búsqueda cae dentro del intervalo del 95 % de la validación cruzada (Tbl. 4, pie).

## Desventajas y límites
- Las superficies de flujo (14–19 % de NRMSE) son la salida peor ajustada, igual que nuestro ε entre las métricas; la tarea con más estructura espacial es la más difícil. No se prueba que sea un techo.
- Sec. 1: las redes extrapolan mal fuera de la expresividad de los datos de entrenamiento; solo cubre W7-X, no configuraciones QI arbitrarias.
- Discusión final (tras los resultados por flujo y campo): para los escenarios estudiados, un conjunto pequeño (~10k muestras) «parece adecuado». Es una afirmación sobre dominio estrecho, no una curva de aprendizaje.
- El error se mide como NRMSE medio, no como máximo ni tasa de cumplimiento: no es comparable con un criterio de factibilidad.

## Relación con nuestro proyecto
(Inferencia nuestra.) Es evidencia de otro grupo y escala de que regresión supervisada con MLP/CNN pequeñas llega a pocos por ciento en magnitudes suaves de una etapa de diseño y falla más en las que tienen estructura espacial fina. No da cifras de cola. La conclusión «con 10⁴ muestras basta» no se transfiere a nuestro caso: allí el mapa es único y de dominio estrecho; aquí es multimodal y de dominio amplio. Puro en inferencia.

## Idea accionable
Ninguna directa. Aporta la forma de reportar error normalizado por la dispersión de los datos (NRMSE), que sirve para comparar la dificultad de ε con la de las otras tres métricas en nuestras tablas.
