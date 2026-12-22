# Longitud de escala del gradiente magnético y distancia bobina-plasma (Kappel, Landreman, Malhotra, 2023)

- **Referencia:** J. Kappel, M. Landreman, D. Malhotra, «The Magnetic Gradient Scale Length Explains Why Certain Plasmas Require Close External Magnetic Coils», 2023. arXiv:2309.11342 (v1, 20 sep 2023; el paper se publicó después en revista, no verificado aquí). Clave `kappel2023gradient`.
- **Nivel de lectura:** texto completo salvo los apéndices A y C (geometría de un hilo circular y paso de coordenadas de flujo a cartesianas), que solo se hojearon; el Apéndice B (escalas alternativas) se leyó en sus cifras. La tabla del Apéndice D no se revisó.
- **Apuestas:** apoya A6 y la idea de objetivo auxiliar de «dificultad de la frontera»; relevante para entender el límite físico de d_CP/a.

## Qué problema resuelve
Se sabe que para algunas fronteras es difícil encontrar bobinas lejanas y para otras no. El paper propone un **proxy barato**, calculable sin diseñar bobinas, de la distancia máxima plasma-bobina que admite una configuración, a campo y complejidad dados.

## Cómo lo hace
- **Definición** (Sec. II, Ec. 12): L_∇B = √2 B / ‖∇B‖_F, con ‖·‖_F la norma de Frobenius del tensor ∇B (3×3, simétrico en un campo sin corriente). Pide dos propiedades: que cada componente de ∇B contribuya, y que sea invariante a rotaciones. Descarta B/‖∇B‖ y el radio de curvatura de las líneas de campo, porque ignoran seis de las nueve componentes cuando B apunta a un eje (Ecs. 4–8).
- **Interpretación**: para un hilo recto infinito L_∇B es exactamente la distancia al hilo (Ec. 17); en general, es una distancia efectiva a la fuente del campo local. El factor √2 calibra eso.
- **Comparación** (Sec. III): para más de 40 configuraciones (QA, QH, QI, tokamaks y otras; Sec. IV, Apéndice D), todas escaladas a a = 1.704 m (ARIES-CS) y campo medio de 5.865 T, resuelve REGCOIL con λ fijado de modo que B_RMS = 0.01 T y con la distancia L (offset uniforme) ajustada hasta que ‖K‖_∞ = 17.16 MA/m (Fig. 5, flujo del algoritmo). Ese valor sale de ARIES-CS: 18 bobinas, d_cc mín = 77.32 cm, usando ‖K‖_∞ ≈ I_pol/(N d_min) (Ecs. 23–24).
- L∇B se evalúa sobre la LCFS con B_coils y ∇B_coils (con virtual casing si β > 0) y se toma el mínimo L*_∇B (Ec. 27).

## Resultados (con sección o figura)
- **R² = 0.941** entre L*_∇B y L_REGCOIL (Fig. 7), con L_REGCOIL variando un factor ~10 en la base (Sec. IV). Cambiar los objetivos B*_RMS y ‖K‖*_∞ dentro de un rango plausible cambia pendiente y ordenada, **no la correlación**.
- Escalas alternativas (Apéndice B, Fig. 11): R² de 0.832 para L_{b·∇b} (radio de curvatura de las líneas de campo), 0.826 para L_∇|B| y 0.924 para L_Maxσ; todas peores que L_∇B (0.941), pero «aún bien correlacionadas» (Sec. IV).
- El mínimo de L_∇B suele estar **en el interior de la sección en forma de judía** (conclusiones, Sec. V), donde la complejidad de las bobinas es mayor; hay correlación espacial entre dónde está ese mínimo y dónde la corriente K óptima es mayor (Sec. IV, Fig. 8, ejemplo de una sola configuración QH; el paper dice que la correlación espacial es más fuerte cerca de la recta de regresión).
- **Tendencia con N_FP** (Sec. IV): las dos configuraciones con mayor separación tienen 1 periodo y las siete siguientes tienen 2; menos periodos admiten bobinas más lejanas.
- La relación ‖K‖_∞ frente a la separación L es monótona a B_RMS fijo (Fig. 4), por lo que ‖K‖*_∞ determina una L única.

- Análisis de sensibilidad (Sec. IV): cambiar B*_RMS o ‖K‖*_∞ dentro de un rango plausible modifica solo pendiente e intersección de la recta de regresión; el paper deja como trabajo futuro estudiar cómo varía esa pendiente.
- (Inferencia nuestra) Qué mide en realidad L_REGCOIL: la distancia de una superficie de offset uniforme, no la distancia mínima de bobinas discretas (el paper lo menciona al hablar de la relación entre ‖K‖ y la separación entre bobinas, Ecs. 23–24, válida en el límite de muchas bobinas).
## Ventajas
- Se calcula con B y ∇B en la superficie; no hace falta optimizar bobinas. Es diferenciable y mucho más rápido que REGCOIL (Sec. V).
- Un buen proxy **monótono** de la distancia lograble.

## Desventajas y límites
- Solo con REGCOIL (potencial continuo, superficie a distancia uniforme). La extensión a filamentos es de Kappel et al. 2026 (ficha aparte).
- Necesita B (y ∇B) sobre la frontera, es decir, un **equilibrio**, no solo los coeficientes de la frontera. No está claro que se pueda calcular desde (r_cos, z_sin) sin una solución de campo.
- Calibrado para una configuración física concreta (campo y tamaño de ARIES-CS); el coeficiente depende de λ y K.
- Evaluado sobre ~40 configuraciones, casi todas QS; solo unas pocas QI.
- No dice nada del **máximo** de B_n, solo de distancia a igual B_RMS.

## Relación con nuestro proyecto
(Inferencia nuestra.) El benchmark fija d_CP/a entre 0.5 y 1.0 como un requisito; los pares (frontera, d_CP) en los que el reference de DESC consiguió un ε bajo serían las fronteras con L∇B alto. L∇B es, por tanto, **una variable oculta que explica la dificultad de la frontera**, y su análogo local (dónde está el mínimo) podría decir *dónde* se concentra el máximo de |B·n|. Como entrada precalculada a la red (en inferencia) exigiría un equilibrio: sería física en el grafo y deja de ser puro. Como **objetivo auxiliar** (cabeza que predice min L∇B/a, y quizá su ubicación en θ, ζ, calculado offline con el equilibrio de DESC) sí es compatible con el modelo puro, porque se descarta al exportar o simplemente no se usa en inferencia. No hemos comprobado si los equilibrios de entrenamiento están disponibles para las 14,496 fronteras.

## Idea accionable
Calcular min L∇B/a offline (JAX en la T4 o NumPy con el equilibrio) para un subconjunto de fronteras de entrenamiento, mirar correlación con log ε de la referencia (condicionando a N_C y d_CP) y, si |ρ| ≥ 0.3 sobre sanos, añadir una cabeza auxiliar. Control: la misma cabeza con una etiqueta barajada entre fronteras (para descartar el efecto de «más parámetros»). Se abandona si el strict en sanos no sube ≥ 3 puntos con 3 seeds.
