# La viabilidad de las bobinas está predeterminada por el plasma (Gil y Kaptanoglu, 2026)

- **Referencia:** P. F. Gil, A. A. Kaptanoglu, «The ability to build vacuum stellarators is predetermined», 2026. arXiv:2612.20126 (v1, 12 dic 2026). Preprint de hace seis días, enviado a Nature Physics (según la ref. 31 de XCoil); sin revisión por pares conocida. Es el «paper acompañante» de XCoil (`gil2026xcoil`, ficha en `L1_bobinas/gil2026_xcoil.md`). Clave `gil2026predetermined`.
- **Nivel de lectura:** resumen, introducción, sección «Coil problem and database», «What determines…», «Coil-difficulty statistics» (Métodos), pie de la Extended Data Fig. 2 y discusión. **No se leyeron** las secciones de tolerancia a errores de campo ni de construcción (Eq. 3–10), ni se pudieron extraer los R² por métrica de la Extended Data Fig. 2 (solo están en la figura).
- **Apuestas:** apoya A1/A2 indirectamente (el ε alcanzable se puede estimar desde la frontera, así que las instancias con ε_max muy bajo no son «imposibles por azar»); no toca A3–A8.

## Qué problema resuelve
Tres preguntas abiertas de diseño: si la dificultad de las bobinas se ve en la frontera, qué la determina y qué ε hay que exigirles. Responde con 2.04 M diseños de bobinas para 193,348 stellarators de vacío: 161,192 de QUASR (QA/QH) y 32,156 QI de ConStellaration (Sec. «Coil problem and database»).

## Cómo lo hace
- Todos los diseños resuelven el mismo problema con XCoil (restricciones duras en longitud, curvatura y distancias), escalados a ARIES-CS (a = 1.70 m, 5.7 T). Cuatro scans de QUASR y **un** scan de ConStellaration con **un** límite de curvatura; cada plasma y número de bobinas se resuelve desde **una sola** condición inicial (Sec. «Coil problem», Discusión).
- **Ley de potencias** (Ec. 2): ε = ε₀ N_c^(−a) n_fp^(−b) A^(−c) κ_lim^(−d); a N_fp y A fijos el ε cae casi con el inverso del cubo del número de bobinas. Explica «la mitad a dos tercios» de la varianza de log ε.
- **Red** (Métodos, «Coil-difficulty statistics»): entradas = coeficientes de Fourier de la frontera hasta orden 12 normalizados por el radio menor, n_fp, helicidad, orden de Fourier, razón de aspecto, número de bobinas, etiqueta del scan (que prescribe los límites) y el desplazamiento del número de bobinas; tres capas ocultas de 256; salidas = logaritmos de métricas finales de las bobinas. También se entrena con las bobinas de QUASR para tener más datos. Validación cruzada de cinco partes **por plasma** más un test separado de una quinta parte; se excluyen diseños divergentes (0.17 % de los QI).

## Resultados (con lugar)
- Sec. «What determines coil–plasma self-consistency» y Fig. 1b: la red, con solo la frontera y los límites del scan, explica **82–92 %** de la varianza de log ε en plasmas no vistos. Techo: plasmas casi duplicados difieren en su ε mínimo en ~5 % de la varianza, de modo que ninguna predicción desde la frontera pasaría de ~95 %.
- La ley de cuatro variables explica 50–67 % (Tbl. 1); añadir medidas de forma de la frontera aporta poco una vez conocidas las cuatro.
- Extended Data Fig. 2 y Sec. «What determines coil shapes»: la misma red predice longitud, curvatura, torsión y distancias de las bobinas «en los tres tipos de plasma»; en QI casi todas las bobinas llegan a los límites de longitud y curvatura, así que esas dos métricas no tienen varianza y se omiten.
- La métrica es la **media** del valor absoluto (ε = ⟨|B_n|⟩/⟨|B|⟩, Ec. 1), no el máximo del benchmark.

## Lo que el paper no dice (verificado en el texto leído)
- No da el número de parámetros ni el tamaño de entrenamiento de la red más allá de «cuatro quintas partes de los plasmas».
- Sí compara con la ley de la Ec. 2 (Fig. 1b), pero los valores de la figura no se pudieron extraer del texto.
- No evalúa fuera de la distribución en esta sección; la limitación «solo funciona cerca de lo que ha visto» está en el apéndice H.6 de XCoil, no aquí.
- Todas las particiones entrenamiento-test mantienen juntos los diseños del mismo plasma (Métodos, cierre): no hay fuga entre números de bobinas del mismo plasma. El techo de ~95 % se estima con pares de plasmas casi duplicados: 1 menos la varianza de la diferencia de logaritmos en un par dividida por el doble de la varianza del logaritmo en la clase.
- No publica (en el texto leído) el R² por métrica de forma de bobina; solo la figura.

## Ventajas
Evidencia independiente de que el ε alcanzable es altamente predecible desde la frontera con una MLP pequeña (3×256) y ~160–190k plasmas. Los autores proponen usar esa red como objetivo barato de la etapa 1 (Discusión).

## Desventajas y límites
- Predice la métrica de calidad de una solución, **no las bobinas**; no hay comparación con un generador de coilsets. La cifra «R² ≈ 0.9» de XCoil (H.7) es este 82–92 %.
- Estudio observacional (lo dicen en la Discusión); una sola salida por plasma y número de bobinas; QI con un solo scan, límites distintos (d_cs ≥ 1.3 m, d_cc ≥ 0.7 m según la ficha de XCoil) a los de CoilStellaration.
- Escala de reactor y vacío; no se compara con CoilStellaration salvo por citarlo.

## Relación con nuestro proyecto
(Inferencia nuestra.) Que ε alcanzable sea predecible desde la frontera (R² log ε ~0.9 con 3×256) apunta a que **la información necesaria para saber qué ε es posible ya está en la entrada**, y que lo difícil en nuestro caso es traducir ese conocimiento en coeficientes que cumplan ε_max como máximo, no saber el objetivo. Una red auxiliar que prediga log ε_min(b, r) podría servir como (a) cabeza auxiliar de entrenamiento o (b) filtro de instancias sanas; es puro si solo se usa en entrenamiento. No es exportable como solución: no produce bobinas.

## Idea accionable
Diagnóstico barato, sin entrenar la red de coilsets: ajustar una MLP 3×256 que prediga log ε_ref (el ε máximo de la referencia, que es el objetivo del benchmark) solo desde la frontera, N_FP y N_C, con separación por frontera, y medir su R² en train y en `val-full`. Si es del orden de 0.9 (como allí para ε medio), el requisito ε_max es casi redundante con la frontera y lo que falla en nuestros modelos es precisión de la salida, no información de entrada; si es mucho menor, el requisito aporta información que el modelo debe usar. Coste: minutos de CPU. No cambia la receta, orienta la Fase 5 (ver `_sintesis.md`).
