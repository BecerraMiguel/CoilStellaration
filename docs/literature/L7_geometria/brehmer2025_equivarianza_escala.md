# ¿Importa la equivarianza a escala? (Brehmer et al., 2025)

- **Referencia:** J. Brehmer, S. Behrends, P. de Haan y T. Cohen, *Does equivariance matter at scale?*, TMLR (julio 2025). arXiv:2410.23179. Clave `brehmer2025equivariance`.
- **Nivel de lectura:** texto completo de §1–5 (problema, modelos, resultados, discusión); apéndices no.
- **Apuestas:** cuestiona usar equivarianza como motor de generalización en nuestro problema; apoya el aumento de datos solo si sus copias están en distribución.

## Qué problema resuelve
Compara un transformer estándar con un transformer equivariante E(3) (el mismo presupuesto de cómputo) sobre interacción de sólidos rígidos con mallas, variando tamaño de modelo, pasos y número de muestras.

## Cómo lo hace
- Banco de pruebas: 4·10⁵ trayectorias de 96 pasos, 3–10 objetos (§3.1). Pérdida: MSE de posiciones de vértices.
- El baseline usa rasgos aleatorios de Fourier (Tancik et al., 2020) para las posiciones y no usa codificación posicional, así que ya es equivariante a la permutación de tokens (§3.2).
- Ajusta leyes de potencia `L(N, D)` y deriva la asignación óptima de cómputo.

## Resultados (con sección o tabla)
- §5, conclusión 1: la equivarianza **mejora la eficiencia en datos**, pero un modelo no equivariante con aumento de datos **la iguala si se entrena suficientes épocas** (Fig. 2).
- Conclusión 2: con cómputo fijo, el equivariante gana en todo el rango probado; pérdida óptima ≈ 1.03/C^0.268 (baseline) frente a 0.14/C^0.236, unas 2 veces menos de pérdida (ec. 8).
- Conclusión 3: la asignación óptima entre tamaño y duración difiere entre ambos.
- Límites declarados: un solo problema, dos familias, FLOPs idealizados, hasta 10¹⁹ FLOPs; no es estado del arte.

## Ventajas
- Ofrece un criterio medible: «¿cuántas épocas de aumento igualan al sesgo?».
- Muestra que el sesgo estructural puede dar un factor constante de pérdida, no solo eficiencia en datos pequeños.

## Desventajas y límites
- La simetría es **exacta y uniforme** en su problema: sus copias son tan probables como los originales (condición que Lawrence et al., 2026 ponen en duda; ver ficha).
- Problema dinámico con datos sintéticos ilimitados (4·10⁵ trayectorias); nuestro régimen son 5,808 fronteras reales.
- El modelo equivariante usa álgebra geométrica; costoso de implementar y no hay nada comparable en ONNX.

## Relación con nuestro proyecto
(Inferencia nuestra y medidas ajenas.)
- **No hay simetría continua que codificar:** el toro fija un eje; la SO(2) alrededor de z se rompe por la simetría de stellarator respecto a φ = 0 y deja solo el medio periodo (discreto). Equivariancia SE(3) o EGNN (satorras2021egnn, solo abstract) no aplica.
- Las simetrías discretas exactas existen, pero medidas por el coordinador sus copias (medio periodo, reflexión Z) caen lejos de los datos; yo lo confirmé con un test de dos muestras (ficha lawrence2026) y con NN a vecinos.
- La simetría θ→−θ sí deja las bobinas **sin cambio** y el 35 % de las fronteras fixed la tiene al revés (medido por el coordinador): esa no necesita red equivariante, se canonicaliza en la entrada (preprocesado gratis).
- Tras canonicalizar, queda **cero** simetría explotable con copias en distribución. La ganancia de generalización tendría que venir de otro sitio (datos nuevos: L3).

## Idea accionable
Ninguna arquitectura equivariante. Experimento de calibración barato: canonicalización de θ en la entrada (ver `_sintesis.md`, E-S1), control sin ella; se descarta si strict en sanos cambia < 1 punto.
