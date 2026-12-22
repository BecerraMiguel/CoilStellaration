# L9 — Otras arquitecturas: VAE, GAN, flujos normalizantes, grafos, KAN y Mamba

Bloque añadido el 2026-12-19, a petición de Miguel, para completar el catálogo (`docs/reports/03b_catalogo_arquitecturas.md`). Pregunta: ¿alguna de estas familias merece un sitio en la comparación de la Fase 5?
**Nivel de lectura:** resumen y las tablas o secciones citadas de cada trabajo, no el texto completo. De `kingma2013autoencoding`, `mirza2014conditional` y `liu2024kan`, solo el resumen. **[inf.]** = inferencia nuestra.

## 1. Respuesta corta
Ninguna pasa por delante de las ocho candidatas principales. VAE, GAN y flujos normalizantes son **formas de generar varias soluciones**, y para eso la familia de difusión y *flow matching* gana en las comparaciones leídas. Grafos, KAN y
Mamba son **formas de construir la red**; sus ventajas publicadas aparecen en mallas grandes, fórmulas simbólicas y secuencias largas, y nuestro problema no es ninguna de las tres.

## 2. Evidencia por familia

| Familia | Dato | Fuente |
|---|---|---|
| **cVAE** | Encuentra las zonas donde están las soluciones, pero rara vez la solución exacta. Su error cambia mucho de un problema a otro: 2.8 × 10⁻⁷ en balística y 1.25 × 10⁻² en un brazo robótico | `ren2020benchmarking`, §6.2 y Tabla 3 |
| **cGAN** | En optimización topológica, un 46.8 % de diseños con material suelto, frente al 5.5 % con difusión | `maze2022diffusion`, Tabla 1 |
| **cGAN** | Los autores la retiran del estudio por colapso de modos y problemas de convergencia, pese a un ajuste extenso | `oubari2025deep`, §V-B |
| **Flujo invertible** | Mejor que un cVAE en cinemática inversa: error medio 0.0139 frente a 0.0368 | `ardizzone2018analyzing`, Tabla 2 |
| **Flujo invertible y GAN** | Con 100,000 ejemplos, error de 0.0200 (invertible) y 0.0174 (GAN), frente a 0.0029 de *flow matching* | `kruger2026how`, Tabla 4 |
| **Grafos** | Simulan mallas de 1,300 a 5,200 nodos uno o dos órdenes de magnitud más rápido que el simulador | `pfaff2020learning`, Tabla 1 |
| **KAN** | A igualdad de parámetros o de operaciones, la MLP gana en 6 de 8 conjuntos de datos tabulares. KAN solo gana con fórmulas simbólicas | `yu2024kan`, §5.1 |
| **KAN** | La versión original con splines es poco precisa y lenta en ecuaciones físicas, y algunas variantes divergen según la seed. En operadores: gana en Burgers (2.7 frente a 5.8 %) y pierde en Darcy (2.2 frente a 1.6 %) | `shukla2024comprehensive`, resumen y Tablas 7 y 9 |
| **Mamba** | Pensada para secuencias largas. En ecuaciones en malla iguala o mejora a la atención que sustituye | `gu2023mamba`, resumen; `cheng2024mamba`, Tablas 1 y 2 |

## 3. Novedades en fusión
- **Curvo et al.** (`curvo2024using`): una red de mezcla de 62 gaussianas diseña plasmas de stellarator con un modelo simplificado (*near-axis*). Reentrenar con sus propias propuestas, ya evaluadas con la física, sube los diseños buenos del
  0.0018 al 20 % en cinco rondas (Tabla 6). Son plasmas, no bobinas. La idea útil es el bucle: proponer, evaluar con física y volver a entrenar **[inf.]**.
- **BoSS** (`padidar2026generative`, octubre de 2026): *flow matching* sobre formas de plasma (180,000 equilibrios). El 43.6 % de sus diseños en vacío cumple el límite de pérdidas, frente al 52.6 % de optimizar con un modelo sustituto; con presión, 60.9 y
  37.6 % (Tabla 1). Tampoco genera bobinas.
- **Corrección a L4.** Allí se dice que no encontramos ningún generativo de bobinas. Un póster de APS DPP 2025 (A. Pavone, *A data-driven approach to relate coil complexity to geometric properties of stellarator configurations*, sesión PP13) menciona
  autoencoders y modelos generativos para agrupar y muestrear bobinas. **Solo lo conocemos por el resumen que muestra un buscador**: la página no se pudo abrir, no hemos visto cifras y no está en `refs.bib`. El artículo posterior del mismo autor
  (`pavone2026geometry`) no usa generativos.

## 4. Encaje con nuestro problema [inf.]
- **cVAE, cGAN y flujos** aprenden a imitar las bobinas DESC, que están en el borde de los cuatro requisitos. Heredan la pega de la difusión (L4 §2.2) sin sus ventajas.
- **Grafos:** con 5 bobinas y conexiones fijas, un grafo es un transformer con la atención recortada a mano. El transformer (ficha 5) ya cubre la idea.
- **KAN:** nuestro límite es generalizar, no aproximar una fórmula. Evaluar splines es más lento.
- **Mamba:** nuestra secuencia tiene 46 elementos. Además, leer en orden no tiene sentido físico para modos de Fourier, y el bucle complica la exportación a ONNX.

## 5. Cuándo reabrir alguna
- Grafos: en `variable_shape`, o con una malla no estructurada (bobinas con sección finita).
- Flujo invertible: si hiciera falta la **probabilidad** de cada diseño, que los demás no dan de forma exacta.
- KAN: para destilar una ley sencilla a partir de una red entrenada, no como modelo principal.
