# Corriente superficial en DESC y corte en bobinas (Panici et al., 2025)

- **Referencia:** D. Panici, R. Conlin, R. Gaur, D. W. Dudt, Y. G. Elmacioglu, M. Landreman, T. Elder, N. Snir, I. Gissis, Y. Nikulshin, E. Kolemen, «Surface Current Optimization and Coil-Cutting Algorithms for Stage-Two Stellarator Optimization», J. Plasma Phys. (en revisión según el preprint), 2025. arXiv:2508.09321 (v1, 12 ago 2025). Clave `panici2025surface`.
- **Nivel de lectura:** resumen, Sec. 1–3, 5, 6 (6.1–6.3) y 7 (conclusiones). Las deducciones de las Sec. 4 y los apéndices (relaciones entre corriente superficial y corrientes netas) solo se hojearon. Es el único trabajo de la lista que describe el stack de **DESC**, el mismo que generó nuestro dataset, pero **no describe la optimización de bobinas filamentarias con Lagrangiano aumentado** que generó los datos (ver «Límites»).
- **Apuestas:** da contexto a A6 (partir de una solución lineal y cortar), A7/A8 (híbridos); apenas toca A1–A5.

## Qué problema resuelve
La literatura previa explica poco el **corte de bobinas** (pasar de un potencial de corriente continuo a filamentos) y las propiedades matemáticas del potencial. El paper las deriva y las implementa en DESC para bobinas modulares y helicoidales.

## Cómo lo hace
- **Dos familias de etapa dos** (Sec. 1): (i) superficie de bobinado fija con corriente superficial y problema lineal de mínimos cuadrados con óptimo global, pero difícil de combinar con otros objetivos de bobinas; (ii) bobinas discretas (filamentarias o de sección finita) con problema no lineal, que admite objetivos de complejidad pero no está atado a una superficie. FOCUS, COILOPT, ONSET y COILOPT++ son de (ii).
- **Formalismo de corriente superficial** (Sec. 3, 5): K = n × ∇Φ, Φ = Φ_sv + (secular, G e I), serie de Fourier doble en (θ′, ζ′); NESCOIL minimiza χ²_B = ∫ (B·n)² dA y REGCOIL añade λ ∫ |K|² dA (Ec. 1.1 y Sec. 5).
- **Corte** (Sec. 6): elegir N_c contornos equiespaciados de Φ con **igual corriente** I/N_coils (modular) o G/N_coils (helicoidal con factor del número de vueltas), con topología según la helicidad de la corriente; algoritmo de «marching squares» para hallar los contornos y ajuste posterior a una curva de Fourier o spline en coordenadas cartesianas (formato `FourierXYZCoil`/`SplineXYZCoil` de DESC).
- Implementación REGCOIL en DESC en CPU y GPU, con derivadas por diferenciación automática (Sec. 7).

## Resultados (con sección o figura)
- Ejemplo (Sec. 6.3, Figs. 4–10): equilibrio de Landreman y Paul 2022 con superficie de bobinado a **0.2 m** de offset constante y λ = 10⁻²⁰ (casi NESCOIL); un conjunto modular con 12 bobinas por medio periodo (24 en total) y uno helicoidal de 16.
- Tras el corte, **el campo normal sube respecto del de la corriente superficial** (Fig. 9 frente a Fig. 8), porque la corriente es constante a lo largo del filamento mientras la corriente superficial puede variar; no se da una cifra. Poincaré razonable con las bobinas (Fig. 10).
- Fig. 4: χ²_B frente a λ para helicidad p = 1 y varios q̄: los valores tienden a los modulares (p = 0) cuando q̄ → ∞.
- Conclusión (Sec. 7): el error del corte tiene **tres fuentes** (número finito de contornos, corriente igual en todos, restricción a una sola superficie), y en la práctica «procede» una optimización filamentaria posterior con corrientes libres.
- Observación en Sec. 7: el resultado de la optimización con filamentos depende «mucho» del **número de bobinas y sus posiciones y corrientes iniciales**, mientras que el enfoque de corriente superficial dependería sobre todo de la superficie de bobinado y la resolución del potencial; no hay medición, es una opinión de los autores.

- Contexto bibliográfico (Sec. 2): NESVD aplica SVD truncado; REGCOIL se reimplementó en Python y se amplió con una métrica de fuerzas entre bobinas; QUADCOIL (Fu et al.) admite objetivos y restricciones lineales y cuadráticos de la corriente (según Panici; XCoil añade que busca óptimos globales por relajación convexa). Solo se leyó lo que dicen estos dos papers, no los originales.
- Estructura del potencial (Sec. 4–6): las corrientes netas (G, I) fijan la topología del contorno (p. ej., I = 0 da bobinas modulares e I = G con q̄ = −1 da helicoidales, Fig. 6); con el potencial discretizado en contornos equiespaciados, la corriente es la misma en todas las bobinas por construcción, y las corrientes de las bobinas modulares suman G.
## Ventajas
- Un recurso actual y abierto para entender cómo se pasa del potencial lineal a bobinas, en el mismo código (DESC) que el dataset.
- Aclara que NESCOIL/REGCOIL tienen **óptimo global** a diferencia de los filamentos (Sec. 1, 5).

## Desventajas y límites
- No hay métricas cuantitativas de ε, distancia o curvatura de los conjuntos cortados; el ejemplo es ilustrativo.
- No describe la optimización filamentaria de DESC (Lagrangiano aumentado con restricciones de distancia y curvatura) que usó CoilStellaration; en nuestro CLAUDE.md se dice que es el método de generación del dataset, pero este paper no lo cubre. No lo afirmamos con otra fuente.
- Corriente constante en cada contorno y una sola superficie: por diseño no llega a ε mínimos.
- El paper declara que no trata la optimización en una etapa (Sec. 1) y solo cita trabajos al respecto (Henneberg, Lee, Giuliani, Jorge).
- Las derivaciones matemáticas (Sec. 4 y apéndices) son el aporte principal y no se verificaron aquí.

## Relación con nuestro proyecto
(Inferencia nuestra.) El arranque REGCOIL del dataset es justamente este procedimiento (potencial → contornos → ajuste a Fourier), y el límite que cita el paper explica por qué ese arranque dista de cumplir ε: error de discretización por corrientes iguales y bobinas finitas. Esto cuadra con nuestro dato de arranque (el arranque aprendido supera al de REGCOIL hasta 300 iteraciones). Una red que predijera **un potencial de corriente + corte** sería híbrida (el corte es un algoritmo, no un grafo diferenciable simple), así que no es la línea de Track A. Sí es un **sesgo físico** de interés para A6 si se predice Φ y se diferencia el corte en la pérdida.

## Idea accionable
No recomendable como experimento de Fase 5 puro; como control, aplicar el corte a una solución REGCOIL de las fronteras `val-full` y medir ε_max y strict frente a nuestra red. Esto da una referencia «lineal+corte» de cuánta precisión pierde el procedimiento clásico y sirve de cota para el «mejor posible con un solo pase lineal». Se abandona si la implementación de DESC exige más de ~1 día de trabajo.
