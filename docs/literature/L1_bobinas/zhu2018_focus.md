# FOCUS: bobinas como curvas libres de Fourier, sin superficie de bobinado (Zhu et al., 2018)

- **Referencia:** C. Zhu, S. R. Hudson, Y. Song, Y. Wan, «New method to design stellarator coils without the winding surface», Nuclear Fusion 58, 016008, 2018 (referencia de revista tomada de la bibliografía de Wechsung et al. 2022). arXiv:1705.02333 (v2). Clave `zhu2018focus`.
- **Nivel de lectura:** texto completo hasta la Sec. 6; solo se hojearon los detalles de LHD (Sec. 5.3).
- **Apuestas:** apoya A6 (parametrización) y A2 (la pérdida normalizada por |B| es la misma que usa nuestro código); da contexto a por qué la red puede heredar el mal condicionamiento.

## Qué problema resuelve
Los métodos tipo NESCOIL/REGCOIL obligan a una superficie de bobinado fija, y una «mala» superficie hace fallar la búsqueda (Sec. 1). FOCUS optimiza **directamente la forma 3D de cada bobina** con restricciones de ingeniería, sin superficie.

## Cómo lo hace
- **Parametrización** (Sec. 2.2): cada bobina es x(t), y(t), z(t), serie de Fourier de orden N_F (Ec. 2). Grados de libertad N_D = N_C [3(2N_F+1)+1], con la corriente de cada bobina como variable libre. Es exactamente el tipo de parametrización de nuestro dataset.
- **Objetivo de campo** (Sec. 3.2, Ec. 4): f_B = (1/2S) ∫ (B·n/|B|)² ds, es decir, **flujo cuadrático medio normalizado por |B| local**. Es la misma normalización que el ε del benchmark, pero con media cuadrática en lugar de máximo.
- **Flujo toroidal** (Sec. 3.3, Ec. 8): como minimizar solo f_B admite la solución trivial I → 0, añade un término que fija el flujo toroidal Ψ. Es el equivalente de nuestro grado de libertad global de las corrientes (la escala), que ellos fijan por flujo y nosotros por B0 = 1 T.
- **Restricciones** (Sec. 3.4): longitud (Ec. 13), separación bobina-bobina, bobina-plasma, curvatura, fuerzas; con pesos w_j y valores deseados f_{j,o}: χ² = Σ w_j ((f_j − f_{j,o})/f_{j,o})² (Ec. 3).
- **Condensación espectral** (Sec. 3.5, Ec. 16): la parametrización no es única, porque δx = x'(t) δu no cambia la geometría pero sí los armónicos. Define un ancho espectral M = Σ n^p (X_c² + X_s² + ...) y lo minimiza **solo con variaciones tangenciales**, sin tocar la física.
- **Derivadas analíticas** (Sec. 4.1, Ecs. 7, 11, 15) y, **como prueba de concepto, descenso de mayor pendiente** con un «tiempo» artificial τ (Sec. 4.2). Comentan que LM (usado en COILOPT) también serviría.

## Resultados (con sección o figura)
- Elipse rotante (Sec. 5.1, Figs. 1–5): partiendo de 16 círculos de radio 0.75 m con N_F = 4, f_B baja de 3.63×10⁻² a 1.26×10⁻⁵ en τ = 10³. **No converge** ni a τ = 10⁶ (Sec. 5.1): señal de mal condicionamiento del problema con un método de primer orden.
- N_F = 1 (bobinas planas) no baja f_B tanto; N_F ≥ 4 no muestra diferencias en este caso (Fig. 4a). Más bobinas dan menos f_B, con un salto notable entre N_C = 32 y 36 (Fig. 4b); con pocas bobinas salen formas «irrealistas» y muy retorcidas (Fig. 5b).
- Radios iniciales distintos conducen a un error final B_n «casi idéntico» y geometrías cercanas, es decir, al mismo mínimo (Fig. 4c; solo para esa configuración y un rango pequeño de radios, y «no mostrado» en detalle).
- Aumentar el peso de longitud w_L entre 10⁻⁶ y 1 reduce la caída de f_B pero acelera la convergencia (Fig. 4d): compromiso explícito precisión-ingeniería.
- W7-X (Sec. 5.2, Figs. 6–8): partiendo de las bobinas reales ajustadas a N_F = 6, f_B pasa de 1.86×10⁻⁴ a 3.56×10⁻⁵ (Fig. 7). Desde círculos de 1.25 m, con N_C entre 50 y 20, recupera superficies cuyo Poincaré se parece al real incluso con 20 bobinas, salvo la cadena de islas 5/5 (Fig. 8).
- Sec. 3.4: colocar las bobinas equiespaciadas en el ángulo toroidal es mejor, porque si no el «ripple» crece rápido.

## Ventajas
- Un solo marco con campo y restricciones; derivadas analíticas; no depende de una superficie.
- La normalización por |B| local deja ε comparable entre configuraciones.

## Desventajas y límites
- Primer orden y no convergido: muestra la lentitud, no una solución rápida. El propio paper dice que no es el algoritmo más rápido y que es un minimizador local (Sec. 6).
- Hay que dar un arranque, y el paper espera que sea REGCOIL/NESCOIL (Sec. 5.1); aquí se usan círculos.
- Solo vacío y solo filamentos; el peso de los términos se elige a mano (pesos «artificiales», Sec. 5.2).
- Objetivo medio cuadrático; no se estudia el máximo de B·n.

## Relación con nuestro proyecto
(Inferencia nuestra.) FOCUS define el problema que DESC resuelve para generar el dataset (mismos 46 DOF por bobina) y su f_B normalizado es el patrón del que sale nuestra pérdida de campo. Dos lecciones: (1) la **condensación espectral** es el análogo de nuestro origen de t: una deriva de calibre que no cambia ε pero sí los coeficientes; nuestro hecho (d) dice que canonicalizarlo no ayudó, y FOCUS tampoco lo propone para el aprendizaje, solo para el condicionamiento numérico del optimizador; (2) el error final **no cambia con el radio inicial** en un caso pequeño, coherente con nuestro hecho (f) (paisaje local benigno), pero no prueba que no haya varios mínimos (ver Giuliani 2024). Modelo puro; nada exportable más allá de la idea de parametrización.

## Idea accionable
Probar un término de regularización de **ancho espectral M** (Ec. 16, exponente p = 2) sobre los coeficientes predichos, con peso pequeño, frente a la receta actual a igual número de parámetros, y mirar d_CC y a·κ (no solo ε), que son los que cambian con el origen de t. Se descartaría si ni ε ni la violación de curvatura mejoran en sanos con 3 seeds.
