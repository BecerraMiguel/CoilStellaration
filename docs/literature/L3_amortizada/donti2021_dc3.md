# DC3: completar y corregir para cumplir restricciones (Donti et al., 2021)

- **Referencia:** P. L. Donti, D. Rolnick y J. Z. Kolter, *DC3: A learning method for optimization with hard constraints*, ICLR 2021. arXiv:2104.12225. Clave `donti2021dc3`.
- **Nivel de lectura:** texto completo.
- **Apuestas:** base de A8 (híbrido); sirve a A6 solo en su versión de cotas con sigmoides.

## Qué problema resuelve
Una red entrenada con penalizaciones o por regresión suele dar soluciones no factibles. DC3 quiere que la salida cumpla las restricciones.

## Cómo lo hace
1. **Completar:** la red predice parte de las variables y el resto se despeja de las igualdades, con fórmula o con Newton; el gradiente pasa por el teorema de la función implícita (§3.1).
2. **Corregir:** aplica `t` pasos de gradiente sobre la violación de las desigualdades, moviéndose sobre las igualdades (§3.2). Usa 10 pasos en los QP y 5 en AC-OPF, al entrenar y en inferencia.
3. Entrena con objetivo + penalizaciones al cuadrado, a través de todo lo anterior.

## Resultados (con sección o tabla)
- **QP convexo** (Tabla 1): factible, con un hueco medio de 10.59 % por instancia. La red sin corrección viola las igualdades (máx. 0.35).
- **No convexo simple** (Tabla 2): factible, hueco 8.02 %.
- **AC-OPF de 57 nodos** (Tabla 3): 0.22 % de hueco en 97 de 100 instancias; en las otras 3 hay violaciones leves.
- **Ablation:** si se quita la corrección al entrenar o la penalización suave, empeora mucho en los QP. Corregir solo en test una red normal no basta.
- Coste: 0.089 s frente a 0.001 s de la red simple en AC-OPF (Tabla 3).
- En otros trabajos, DC3 sale peor parado en optimalidad: 6.2 % de hueco frente a 0.18 % de PDL en el mismo tipo de QP (`park2022selfsupervised`, Tabla 1).

## Ventajas
- Igualdades exactas por construcción cuando hay fórmula o Newton fiable.
- Entrena sin etiquetas.

## Desventajas y límites
- **La corrección es un optimizador desenrollado**: evalúa las restricciones y su gradiente en inferencia.
- Solo hay garantía de convergencia con restricciones lineales (§3.2).
- La factibilidad se paga con optimalidad.
- Las capas posteriores no cambian el veredicto para nosotros: HardNet tiene fórmula cerrada solo para restricciones afines, y para convexas propone un solver
  (`min2024hardnet`, §4); FSNet minimiza la violación dentro del grafo (`nguyen2025fsnet`).

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **No es compatible con el modelo puro.** Nuestras restricciones son una ε que exige Biot–Savart y mínimos y máximos no convexos de las curvas. Corregirlas en el grafo es
  evaluar física en inferencia: Track B. Es lo que ya hacen las entradas con LM.
- La completación tendría un análogo: dadas las curvas, las corrientes que minimizan B·n salen de un problema lineal. También necesita Biot–Savart: híbrido.
- Lo compatible con «puro» son las cotas directas sobre salidas, como las sigmoides que DC3 usa para los generadores (App. C.2). Aquí no hay ninguna cota de ese tipo que
  garantice d_CC, d_CP, κ o ε.
- **La corrección sí puede usarse para entrenar**: la salida corregida sirve de objetivo y en inferencia queda solo la red.

## Idea accionable
Corrección como profesora: calcular al entrenar `ŷ + Δ`, con Δ un paso de corrección, y acercar la red a ese punto tratado como constante. Es E3, desarrollado en
`holl2021_actualizacion_fisica.md`, que usa un paso de segundo orden en vez de gradiente.
- **Control:** receta actual con igual tiempo de T4.
- **La descartaría:** no mejorar ε en validación a igual tiempo.
