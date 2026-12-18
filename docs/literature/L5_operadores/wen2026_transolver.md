# Transolver y por qué funciona (Wu et al., 2024; Wen y Mishra, 2026)

- **Referencias:** Haixu Wu et al., *Transolver: A Fast Transformer Solver for PDEs on General Geometries*, ICML 2024, arXiv:2402.02366v2 (`wu2024transolver`).
  Shizheng Wen, Siddhartha Mishra, *Does Transolver really need a Transformer?*, 2026, arXiv:2609.32525v2 (`wen2026transolver`).
- **Nivel de lectura:** Wu: §3, §4 y apéndice B (datos y configuración). Wen: §1–3 completas y tabla 1; teoría (§4) y apéndices, en diagonal.
- **Apuestas:** ninguna de A1–A8. Cuestiona que la atención sea lo esencial en un codificador de geometría.

## Qué problema resuelve
Una atención entre miles de puntos de malla es cara y difusa. Transolver agrupa los puntos en unas decenas de «rebanadas» aprendidas y aplica atención solo entre ellas. Wen y Mishra preguntan qué
parte de ese diseño da la precisión.

## Cómo lo hace
- Cada punto se reparte con un softmax entre M rebanadas (M = 32–256); cada rebanada se resume en un token; atención entre tokens; y se devuelve a los puntos (ec. 1–4 de Wu).
- En paralelo hay un MLP puntual residual a resolución completa.
- Wen y Mishra lo leen como un operador integral de rango M con base aprendida, pariente de la FNO: ahí la base son los senos y cosenos.
- Su estudio quita piezas de una en una en 9 problemas de fluidos 3D, con la misma configuración (3.87 M de parámetros), y 3 seeds en la comparación principal.

## Resultados (con sección o tabla)
- **Wu, tabla 2**, error relativo con ~1,000 datos: Transolver 0.0053 en perfil, Geo-FNO 0.0138, F-FNO 0.0078; en Darcy, 0.0057 frente a 0.0108 de la FNO; en Navier–Stokes, 0.0900 frente a 0.1556.
  El paper iguala parámetros con otros transformers, no dice haberlo hecho con las FNO.
- **Wen, tabla 1:** cambiar la atención entre tokens por un mapa lineal fijo deja el error entre −2.6 % y +7.9 % en los 9 problemas. **La atención es prescindible ahí.**
- Quitar todo el acoplamiento entre puntos (solo MLP puntual) multiplica el error por 1.04–5.6. No lo arregla ensanchar el MLP (112 % de parámetros).
- Resumir **una sola vez** en tokens y hacer todo el cálculo sobre ellos multiplica el error por 2.2–6.8. La mayor parte se debe a que falta el decodificador puntual: al añadirlo, en
  una tarea baja de 2.87 a 1.28 veces (§3).
- Las rondas de acoplamiento necesarias crecen con lo no local que sea el operador (§3).

## Ventajas
- No necesita malla uniforme ni FFT; solo matmul y softmax, todo estándar en ONNX.
- El estudio de 2026 es una ablación limpia, con control de capacidad.

## Desventajas y límites
- Todo es predicción de campos por punto. Nuestra salida son 230 números, y no hay ninguna prueba de esto en problemas de diseño.
- Wen y Mishra es un preprint; las variantes secundarias tienen una sola seed.
- Con ~1,000 datos en Wu et al.; no informa sobre 50,000–150,000 filas.

## Relación con nuestro proyecto
Inferencia nuestra:
- Lo que hace falta es **algún** acoplamiento global repetido más un procesado puntual. Para una frontera suave sobre un toro, la base de Fourier de la FNO ya es adecuada, y más barata de
  regularizar que aprender las rebanadas. No hay razón para preferir Transolver a una F-FNO aquí.
- Nuestro caso se parece a «resumir una vez» (frontera → bobinas), que en sus pruebas es lo peor. Pero la causa principal era la falta de un decodificador **por punto**, y nosotros no
  predecimos puntos. El aviso vale solo a medias: conviene que las bobinas lean la frontera **varias veces** (atención cruzada en cada bloque), no un único vector agrupado.
- Para la atención **entre bobinas** esto no dice nada: ahí los tokens son las bobinas y la salida (eso es de L7).
- Puro y exportable.

## Idea accionable
Control barato dentro del diseño P1: cambiar la rama espectral por una mezcla global mínima (media de la malla sumada a cada punto). Si iguala a la F-FNO, el codificador solo necesitaba
contexto global, y la FNO no aporta nada propio.
