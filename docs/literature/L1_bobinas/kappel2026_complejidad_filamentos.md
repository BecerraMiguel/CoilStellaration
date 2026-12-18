# L∇B y complejidad de bobinas filamentarias: régimen de «ripple» (Kappel, Landreman, Jurašić, Henneberg, 2026)

- **Referencia:** J. Kappel, M. Landreman, P. Jurašić, S. A. Henneberg, «How Does The Magnetic Gradient Scale Length Influence Complexity of Filamentary Coils in Stellarators?», 2026. arXiv:2602.18974 (v1, 21 feb 2026). Clave `kappel2026complexity`. Jurašić trabaja en Proxima Fusion (afiliación del paper).
- **Nivel de lectura:** resumen, Sec. I–II, Sec. III A–B (parcial: se leyó el método y los párrafos de «ripple»), Sec. IV y conclusiones. Las simulaciones de partículas alfa (resto de Sec. III) y los apéndices no se leyeron.
- **Apuestas:** apoya A6 y la hipótesis de que el máximo de ε lo fija el ripple local; cuestiona implícitamente que bajar el error medio alcance.

## Qué problema resuelve
Kappel et al. 2023 mostraron que L∇B predice la distancia plasma-bobina con REGCOIL (potencial continuo). Aquí se comprueba si vale para **filamentos** y si sirve como objetivo de optimización de la frontera.

## Cómo lo hace
Tres conjuntos de datos:
1. **Subconjunto de 3,027 configuraciones de QUASR** (optimización de una sola etapa; Sec. II).
2. **Familia QH optimizada para mejorar min L∇B** y bobinas por continuación en longitud (Sec. III): objetivo f = w_{B·n} ∫(B_total·n)²/∫B² + w_cc penalización de distancia + (l_n − l*_i)² + penalización de distancia bobina-superficie (Ec. 4); 6 bobinas por medio periodo, **corriente fija**, 20 longitudes objetivo entre 1.11 y 3.60 m por bobina, bobinas iniciales en círculos normales al eje, SIMSOPT.
3. **98 equilibrios de β finito con frontera aleatoria** (N_FP = 2, A = 6, ι medio 0.445–0.455, Sec. IV), 6 bobinas por medio periodo, L∇B calculado con B_coils y ∇B_coils (virtual casing).

## Resultados (con sección o figura)
- QUASR (Sec. II, Fig. 1): **R² = 0.944** entre min(L∇B)/a y min(d_cs)/a; parte de esa correlación se debe a la razón de aspecto. Normalizando por R0 en lugar de a, R² baja a **0.644**. L_∇∇B (norma de ∇∇B) correlaciona mejor con min(d_cs) (Fig. 3).
- Correlación espacial (Sec. II, Fig. 5): el punto de mínimo L∇B está cerca del punto de mínima distancia bobina-superficie: Δ medio 0.18 (L∇B) y 0.14 (L∇∇B) frente a 0.43 para puntos al azar; en 44.5 % y 62.7 % de los equilibrios Δ < 0.1, frente a 3.05 % al azar.
- **Régimen de ripple** (Sec. III B, Figs. 12–13): con bobinas cortas y cercanas, **el error de B·n está dominado por el ripple**, un patrón de franjas poloidales como las bobinas modulares; con la longitud adecuada el máximo de B·n baja **más de dos órdenes de magnitud** (Fig. 13: min(d_cs)/a de 0.0214 a 0.103). Más allá de una longitud crítica, la longitud extra se usa para reducir el error «de orden superior» y las bobinas se vuelven más no planas. La zona de ripple alto queda en el **lado interior** (Fig. 13).
- En ese régimen **L∇B no predice** la distancia: lo que cuenta es la diferencia entre longitud por bobina y perímetro de la sección más cercana (Sec. III B).
- Sec. IV (frontera aleatoria): el patrón se repite pero con **más dispersión**; dos equilibrios con casi el mismo min(L∇B)/a (0.710 y 0.707) y el mismo min(d_cc)/a (≈ 0.36) tienen min(d_cs)/a de 0.839 y 0.486 (Fig. 23); en uno el mínimo de L∇B queda en el lado exterior y en el otro en el interior. El paper concluye que L∇B sirve más como objetivo de optimización entre fronteras parecidas que como comparador entre fronteras muy distintas.

- Hallazgo adicional (Sec. II, Fig. 3): la norma de ∇∇B (escala L_∇∇B) correlaciona todavía mejor con min(d_cs); los autores avisan de que podría ser mala como objetivo, porque calcularla con precisión exige alta resolución.
- Las bobinas de QUASR en el subconjunto usado se filtraron para que todas las corrientes fluyan en el mismo sentido y con I_min/I_max > 0.5 (lo ideal sería 1; 0.5 fue el corte mínimo antes de que empeorase la correlación), porque con corrientes de signo opuesto o muy desiguales una bobina equivale a una de corriente casi nula y L_∇B deja de ser un buen proxy (Sec. II).
- Conclusión del paper sobre el uso: sirve más como objetivo de optimización entre fronteras parecidas que como comparador entre fronteras muy distintas.
## Ventajas
- Muestra con datos de filamentos (no solo potencial continuo) que el proxy mantiene la tendencia, y **explica el mecanismo del ripple**.
- Conjuntos grandes (3,027 y 98 configuraciones, más una familia QH).

## Desventajas y límites
- QUASR son cuasisimétricos de vacío optimizados en una etapa con 12 bobinas totales; la frontera aleatoria es de N_FP = 2 y razón de aspecto 6, un subconjunto pequeño y filtrado de lo que cubre nuestro dataset (N_FP 2–5, QI).
- Corriente fija e igual en todas las bobinas (Sec. III), a diferencia de nuestro caso, donde las corrientes son libres.
- Los resultados son tendencias con R² moderados cuando las fronteras difieren (0.644 con normalización a R0); no hay predictor por frontera con intervalo de error.
- Es un paper de física de diseño, no de aprendizaje; la medida de «error de campo» es la integral cuadrática normalizada, y aunque se habla del «máximo de B·n», no se estudia su relación con la media.

## Relación con nuestro proyecto
(Inferencia nuestra.) Es el resultado más cercano a nuestra pregunta del **máximo**: el máximo de |B·n| depende de dónde están las bobinas más cercanas (lado interior de la sección en forma de judía) y del ripple entre bobinas contiguas, no solo del error medio. Cuadra con lo que medimos: en la referencia, el cociente ε_max/ε_mean tiene mediana ≈ 7.5 en objetivos sanos (cálculo propio en `_sintesis.md`). Para la red: el término de campo debería pesar sobre todo los **picos locales de ripple** (cerca de las bobinas más próximas), que es lo que hace una pérdida con hinge sobre un umbral relativo; y un error pequeño de la red en la posición de la bobina más cercana al plasma produce un pico local de B·n mayor que el mismo error en una bobina lejana. Modelo puro; la información de «dónde» se puede dar como cabeza auxiliar (posición del mínimo de d_CP) sin física en el grafo.

## Idea accionable
Medir, en las predicciones de la receta actual sobre `val-full`, **dónde** (θ, ζ) cae el máximo de |B·n| y si coincide con la bobina más cercana al plasma. Si > 50 % de los fallos de ε se localizan a < 0.1 a de la bobina más cercana, entonces probar un peso adicional en la pérdida de campo ∝ 1/d_local (o un muestreo no uniforme de la rejilla de la frontera sobre los puntos próximos a las bobinas). Control: mismo número de puntos con rejilla uniforme. Se descarta si el strict en sanos no sube ≥ 3 puntos.
