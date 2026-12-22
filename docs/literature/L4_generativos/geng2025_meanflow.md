# MeanFlow: generar en un paso sin destilar (Geng et al., 2025)

- **Referencia:** Z. Geng, M. Deng, X. Bai, J. Z. Kolter y K. He, *Mean Flows for One-step Generative Modeling*, 2025 (preprint en la versión leída). arXiv:2505.13447. Clave `geng2025mean`.
- **Nivel de lectura:** §1–5.2; apéndices, no.
- **Contexto consultado en parte:** flow matching (`lipman2023flow`, §6), flujo rectificado (`liu2022flow`, resumen), modelos de consistencia (`song2023consistency`, resumen), *shortcut*
  (`frans2024one`, resumen), *distribution matching* (`yin2023one`, resumen y §1). DDPM (`ho2020denoising`) queda como mención: es el origen de la familia.
- **Apuestas:** neutral para A5: quita la excusa del número de pasos, no la de la precisión.

## Qué problema resuelve
Flow matching entrena una red que dice **hacia dónde moverse en cada instante** para ir del ruido al dato. Para generar hay que dar muchos pasos pequeños. Con uno solo, el resultado es malo porque el
camino se curva.

## Cómo lo hace
- La red aprende la **velocidad media** de un tramo, no la instantánea. Con ella, un paso cubre todo el camino: `dato = ruido − u(ruido, 0, 1)` (ec. 12).
- Una identidad exacta (ec. 6) relaciona las dos velocidades y da la pérdida. Necesita una derivada direccional (`jax.jvp`) al entrenar, con menos de un 20 % de tiempo extra (§4.1).
- No hace falta profesor, ni destilar, ni calendario especial.

## Resultados (con sección o tabla)
Calidad de imagen en ImageNet 256×256 (FID, menor es mejor; Tabla 2):

| Método | Pasos de red | FID |
|---|---|---|
| iCT (consistencia) | 1 | 34.24 |
| Shortcut | 1 | 10.60 |
| **MeanFlow XL/2** | 1 | **3.43** |
| **MeanFlow XL/2, más épocas** | 2 | **2.20** |
| DiT (muchos pasos) | 500 | 2.27 |

- Un flow matching corriente con un solo paso fracasa: FID 328.91, frente a 61.06 con MeanFlow en la misma red pequeña (Tabla 1a).
- Una derivada mal calculada lo estropea del todo: 268–329 en dos variantes (Tabla 1b).
- En flow matching, el error numérico baja al aumentar los pasos, y los caminos rectos piden un 60 % de los pasos de la difusión para el mismo error (`lipman2023flow`, §6.2 y Fig. 7).

## Ventajas
- Un solo entrenamiento y una sola evaluación de red.
- Fácil en JAX y sin nada raro en la exportación: la derivada solo se usa al entrenar.

## Desventajas y límites
- **FID no mide precisión.** Mide si un conjunto de imágenes se parece a otro. Ninguno de estos trabajos da el error geométrico de una salida.
- La red del resultado principal tiene 676 M parámetros.
- Sigue siendo regresión sobre datos: hereda sus límites.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Presupuesto de precisión:** dos soluciones de la misma frontera distan 0.59 a, unos 65 mm con a ≈ 0.11 m. Strict tolera 0.05–0.5 mm: el error de la red tendría que ser del
  0.1–0.8 % de la dispersión que aprende. S ≈ 0.9 pediría un 2 %.
- No encontramos evidencia de que un generativo de pocos pasos llegue ahí sin física. El caso más parecido, en plasmas de stellarator, se queda en errores del orden del 1–12 % (ficha de Padidar).
- Los pasos no son nuestro problema: con 1–4 evaluaciones de una red de 7.3 M seguimos en milisegundos. El problema es la precisión de cada salida.

## Idea accionable
Ninguna por ahora. Si E3 abre la puerta, MeanFlow sería el profesor más barato: un entrenamiento y un paso.
- **Control:** la regresión MSE actual, para saber cuánto de su fallo es promediar modos y cuánto es falta de precisión.
- **La descartaría:** strict sano similar al de la regresión (≤ 1 %) antes de añadir física.
