# ReNO: aliasing en operadores neuronales (Bartolucci et al., 2023)

- **Referencia:** Francesca Bartolucci, Emmanuel de Bézenac, Bogdan Raonić, Roberto Molinaro, Siddhartha Mishra, Rima Alaifari. *Representation Equivalent Neural Operators:
  a Framework for Alias-free Operator Learning*. NeurIPS 2023. arXiv:2305.19913v2. Clave `bartolucci2023representation`.
- **Complemento leído entero:** Colagrande et al. (2026), *Limits of Resolution Equivariance in Fourier Neural Operators*, taller AI&PDE de ICLR 2026, arXiv:2606.00677. Clave `colagrande2026limits`.
- **Nivel de lectura:** §1, §3–6 y apéndice C; teoría de marcos (§2) solo las definiciones.
- **Apuestas:** ninguna de A1–A8. Fija malla y modos si se usa una FNO.

## Qué problema resuelve
Un operador neuronal se presenta como una función entre funciones, pero se calcula en una malla. ¿Cuándo coinciden las dos cosas? Si no coinciden, hay *aliasing de operador*: el
resultado depende de la malla y se rompen simetrías del operador continuo.

## Cómo lo hace
- Define el error de aliasing de un operador: la diferencia entre la versión continua y la que se obtiene pasando por las muestras (def. 3.1).
- Una red es ReNO si ese error es cero en **cada** capa (def. 3.4).
- Analiza arquitecturas (§4): la convolución espectral de la FNO cumple; **la activación puntual no**, porque σ(f) tiene frecuencias por encima de las de f. La CNO cumple porque
  filtra alrededor de la activación.

## Resultados (con sección o tabla)
- Fig. 2 (entrenadas en resolución 61, operador sintético con banda 30): CNN y FNO acumulan error al cambiar de malla; CNO no lo hace por encima de la resolución de entrenamiento.
- Tabla 1: en FNOs entrenadas con distinta penalización, el error de equivalencia y el de equivarianza a traslaciones crecen casi a la par (de 10 % y 11 % hasta 99 % y 104 %). **El aliasing rompe simetrías.**
- Fig. 3: ReLU y GELU sobre una señal de banda 20 producen energía fuera de la banda.
- **Colagrande et al.** (Darcy, 1,000 datos): ejecutar la FNO en una malla más fina que la de entrenamiento da peor resultado que ejecutarla en la original e interpolar; aparece una cola espuria
  de alta frecuencia (fig. 1). Con pocos modos (4 × 4, 8 × 8), las capas internas concentran la energía en bajas frecuencias y las altas las regenera el decodificador final (fig. 2).
  El aliasing hace un doble papel: mezcla modos dentro de la distribución y estropea el cambio de malla.

## Ventajas
- Separa lo que aporta el truncado (ninguna fuga) de lo que aporta la no linealidad (aliasing).
- Da una receta: activar en una malla más fina y volver a filtrar.

## Desventajas y límites
- No muestra que un modelo sin aliasing sea **más preciso a malla fija**. Mide consistencia entre mallas y equivarianza.
- Los experimentos son sintéticos y pequeños.
- Colagrande et al. es un artículo de taller con un solo problema.

## Relación con nuestro proyecto
Inferencia nuestra, con una medida propia sobre 400 fronteras de train (N_FP = 3; `data/literature/L5_operadores/espectros.py`, solo NumPy):

| Canal de la frontera | Energía con \|m\| > 4 o \|n\| > 4 | Ídem, corte en 8 | Error L2 al muestrear en 32 × 32 |
|---|---|---|---|
| R, Z | 0 | 0 | 0 |
| Normal (3 componentes) | 2–4 % | 0.4–0.8 % | 3–4 % |
| Elemento de área | 2.8 % | 0.1 % | 0.8 % |
| Curvatura media H | 59 % | 31 % | 43 % |
| Curvatura gaussiana K | 75 % | 50 % | 63 % |

Medianas; la energía no incluye la media de cada canal.

- **Las curvaturas crudas no se deben usar como canales en 32 × 32**: tienen picos que la malla no resuelve. Si se quieren, se calculan en ≥ 128 × 128, se comprimen (por ejemplo, asinh) y se filtran.
- Normal y área sí sirven, calculadas en 64 × 64 (error < 1 %) y filtradas a |m|, |n| ≤ 8 antes de bajar a 32 × 32.
- **Como la malla queda fija, el aliasing interno no es un riesgo para la nota**; sí puede serlo si la red aprende a depender de la fase de la malla. Igual que D-026, conviene
  desplazar la malla al azar al entrenar o comprobar que la salida no cambia.
- La simetría de stellarator, (θ, ζ) → (−θ, −ζ), se conserva exactamente en una malla que contiene los puntos 0 y π: permuta nodos.
- Puro y exportable.

## Idea accionable
Antes de entrenar ninguna FNO: test unitario que desplace la malla media celda y mida el cambio de las bobinas. Debe quedar por debajo de 0.05 mm, que es donde empieza a perderse strict.
Si no lo cumple, subir la malla o filtrar alrededor de las activaciones.
