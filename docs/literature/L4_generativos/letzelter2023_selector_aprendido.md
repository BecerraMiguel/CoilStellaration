# Multi-hipótesis con puntuación aprendida (Letzelter et al., 2023)

- **Referencia:** V. Letzelter, M. Fontaine, M. Chen, P. Pérez, S. Essid y G. Richard, *Resilient Multiple Choice Learning: A learned scoring scheme with application to
  audio scene analysis*, NeurIPS 2023. arXiv:2311.01052. Clave `letzelter2023resilient`.
- **Trabajo hermano leído en parte** (§1–4.2, §5–6): D. Perera, V. Letzelter et al., *Annealed Multiple Choice Learning*, NeurIPS 2024. arXiv:2407.15580. Clave `perera2024annealed`.
- **Nivel de lectura:** §1–5 y apéndice B.1.
- **Apuestas:** apoya que A5 se pueda entrenar sin colapso; cuestiona que el selector salga gratis.

## Qué problema resuelve
El WTA normal tiene dos defectos: cabezas que nunca ganan y no aprenden (**colapso**), y cabezas que dan respuestas sin sentido sin avisar (**exceso de confianza**). En inferencia nadie sabe
cuál usar.

## Cómo lo hace
- **rMCL:** cada hipótesis lleva una segunda cabeza, de 0 a 1, que aprende con entropía cruzada si esa hipótesis va a ganar (ec. 6). Se suma a la pérdida WTA. Las dos cabezas comparten tronco.
- **aMCL (2024):** sustituye «solo aprende la mejor» por un reparto suave según la pérdida, con una temperatura que baja a cero durante el entrenamiento (ec. 5 y 6). Al principio todas
  aprenden; al final, solo la ganadora. El reparto se trata como constante al derivar.

## Resultados (con sección o tabla)
- **El selector aprendido arregla la distribución.** Con dos fuentes de sonido sin eco, la distancia entre distribuciones baja de 44.41 (WTA) a 13.87 (rMCL) (Tabla 1, D2).
- **A cambio empeora algo la mejor hipótesis:** error de oráculo 7.16 frente a 6.53 en ese caso. Los autores dicen no saber por qué (§5).
- **Más hipótesis no siempre ayudan al conjunto:** de 5 a 20, el oráculo mejora de 7.16 a 3.61, pero la distancia que pondera con las puntuaciones empeora de 13.87 a 16.04 (Tabla 4, D2).
- **Con un solo objetivo por entrada, una cabeza gana en esa distancia**: 3.97 frente a 7.04 (Tabla 1, D1).
- **Conjunto de redes independientes:** peor oráculo que el WTA con varias fuentes, 16.91 frente a 6.53 (Tabla 1, D2). Las redes independientes tienden al mismo centro (§3.4).
- **Colapso:** no lo vieron en sus datos reales (§4.3 y B.1). En separación de voz, aMCL sí lo observa en algunas seeds: 16.30 ± 0.59 dB con WTA y 16.85 ± 0.13 con temperatura (Tabla 3 de aMCL).
- Medida de colapso que proponen: el histograma de cuántas veces gana cada cabeza en validación (B.1).

## Ventajas
- Todo en un solo pase y con coste casi nulo en parámetros.
- La temperatura evita a la vez las cabezas muertas y el sesgo hacia la media de la relajación con ε fijo.

## Desventajas y límites
- La puntuación predice **quién ganará**, no **si la respuesta es válida**. No es lo mismo si todas fallan.
- Ninguno mide el acierto de «quedarse con una»: usan oráculo o distancia entre distribuciones.
- aMCL añade un calendario de temperatura delicado y pide enfriar despacio (§6 de aMCL).
- Salidas de 2 números en rMCL (dos ángulos), frente a nuestras 230.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Nuestro selector debería predecir la **peor violación** de cada hipótesis, no su probabilidad de ganar. Podemos calcular esa etiqueta al entrenar porque tenemos las métricas en JAX.
- **Trampa con la generalización:** si la red resuelve casi todo lo que ve al entrenar, el selector apenas verá fallos ni casos reñidos. Aprendería a decir «todo bien». Tiene que entrenarse con
  predicciones sobre fronteras que los generadores no hayan visto.
- Las redes independientes tienden a coincidir: nuestras 6 seeds lo confirman (correlación de aciertos 0.885; `_sintesis.md`, §3).
- Puro: las cabezas y el selector son capas normales.

## Idea accionable
Antes de entrenar hipótesis nuevas, medir si un selector sin física distingue bien entre las seeds que ya tenemos (E2 de la síntesis).
- **Control:** elegir al azar y elegir siempre la misma seed.
- **La descartaría:** error relativo mediano mayor del 10 % al predecir ε de una bobina en fronteras nuevas.
