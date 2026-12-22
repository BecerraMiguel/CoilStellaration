# Redes en el espacio nulo (Schwab et al., 2018; Frikel et al., 2023–2026)

- **Referencia:** J. Schwab, S. Antholzer, M. Haltmeier. *Deep Null Space Learning for Inverse Problems: Convergence Analysis and Rates*.
  Inverse Problems, 2019. arXiv:1806.06137. Clave `schwab2018nullspace`. Continuación: J. Frikel, S. Göppel, M. Haltmeier,
  *Data-proximal null-space networks for inverse problems*, arXiv:2309.06573v3 (noviembre de 2026). Clave `frikel2023proximal`.
- **Nivel de lectura:** Schwab, texto completo. Frikel, secciones 1 y 5.3–5.4 con tablas 2 y 3. También `schwab2018regnets`, secciones 1–4.2.
- **Apuestas:** fundamento de la variante (c) de la idea modular. Roza A6 y A8.

## Qué problema resuelve
Se parte de una primera reconstrucción que ya encaja con los datos medidos y se quiere que una red la mejore **sin estropear ese encaje**. Traducido a nuestro
caso: un módulo geométrico que arregle las bobinas sin tocar el campo.

## Cómo lo hace
- **Red en el espacio nulo (Schwab, ec. 1.3):** L = Id + (Id − A⁺A)·N. La corrección de la red N se proyecta sobre las direcciones que el operador
  lineal A no ve, así que A·L(x) = A·x siempre, por construcción.
- **Red con presupuesto (Frikel, ec. 1.2):** permite también movimientos que sí cambian los datos, pero con un tope: ‖A(f(z) − z)‖ ≤ β.
- **Motivo:** muchos valores singulares son pequeños pero no nulos. Un espacio nulo estricto bloquea direcciones casi inocuas y útiles
  (`schwab2018regnets`, §1; Frikel, §1.2).

## Resultados (con sección o tabla)
- Schwab es **solo teoría**: convergencia y tasas (teoremas 2.4, 2.8, 3.3). No trae experimentos; lo deja para trabajo futuro (§4).
- **Frikel, tabla 2** (tomografía de ángulo limitado, 500 objetos, 2 seeds), error cuadrático medio ×10⁻⁴ con punto de partida Tikhonov:

| Sin red | Red libre | Espacio nulo estricto | Con presupuesto |
|---|---|---|---|
| 12.13 | **0.362** | 7.59 | 0.369 |

- Con punto de partida TV: 5.49, **1.44**, 3.92 y 1.75.
- **Observación 5.1:** la red de espacio nulo es un subconjunto de la de presupuesto, y esta, de la libre. Restringir la clase solo puede
  **subir** el mejor error esperado en datos como los de entrenamiento. La ventaja es la garantía, no la precisión.
- **Tabla 3:** la red libre cambia los datos hasta 9.56 veces el nivel de ruido; la de presupuesto nunca pasa del suyo.

## Ventajas
- Única familia que **garantiza** que un módulo no pisa a otro, si el operador es lineal y se proyecta en inferencia.
- El presupuesto β es una forma natural de decir «puedes tocar un poco el campo».

## Desventajas y límites
- A es lineal. Nuestro mapa de coeficientes a B·n no lo es en la geometría; J cambia con cada coilset.
- La garantía viene de proyectar **dentro** de la red. Penalizar ‖J·Δ‖² al entrenar no garantiza nada en una instancia nueva.
- Solo dos seeds en Frikel.

## Relación con nuestro proyecto
*Inferencia nuestra.*
- **Es el mejor argumento en contra de un espacio nulo estricto.** El requisito que falla es ε, en el 97 % de los fallos. Prohibir al segundo módulo mejorar el
  campo le quita la única tarea pendiente en el 60–69 % de los casos.
- Proyectar en inferencia exige J, o sea Biot–Savart en el grafo: sería híbrido (Track B). La versión pura solo puede ser una penalización de entrenamiento.
- **No hace falta el jacobiano.** Si la pérdida de campo ya se calcula a la salida del módulo de campo (c₁) y a la salida final (c₂), la diferencia
  r(c₂) − r(c₁) punto a punto es el cambio exacto, sin linealizar y sin coste extra. J·Δgeo es su aproximación de primer orden.
- Mejor **unilateral**: penalizar solo donde c₂ empeora |B·n|/|B| por encima del umbral, y dejar libre la mejora.
- La tradición robótica de prioridades (`siciliano1991general`, `dietrich2015overview`; solo metadatos y resumen) usa esta proyección, con J conocido en cada instante.

## Idea accionable
En la cadena campo → geometría, comparar tres penalizaciones con el mismo λ inicial: ninguna, simétrica (cambio de campo al cuadrado) y
unilateral con umbral.
- Medir en objetivos sanos la **fuga** ‖r(c₂) − r(c₁)‖ / ε_max, strict y el % que cumple ε.
- Descarte del espacio nulo: la simétrica no supera a «ninguna», o la unilateral iguala a la simétrica con más fuga (importa no empeorar, no la ortogonalidad).
