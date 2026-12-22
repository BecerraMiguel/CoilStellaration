# Muestrear las instancias según su residuo (Toscano et al., 2025)

- **Referencia:** J. D. Toscano, D. T. Chen, V. Oommen, J. Darbon y G. E. Karniadakis, *A Variational Framework for Residual-Based Adaptivity in Neural PDE Solvers and Operator Learning*, 2025 (preprint). arXiv:2509.14198 (v2). Clave `toscano2025variational`.
- **Nivel de lectura:** resumen, §3.2, §4.3, §5.2, §6 y Algoritmo 2 (apéndice C.4). Contexto: `zhang2022hardness` (método y experimentos), `jiang2021prioritized` (método y resultados), `li2021tilted` (§2 y §5).
- **Apuestas:** fuera de A1–A8; completa a A4 («datos por física»).

## Qué problema resuelve
Con puntos e instancias uniformes, la media la dominan los casos fáciles. El artículo ordena los métodos que dan más peso a los residuos grandes y los lleva a operadores, donde hay dos
niveles: las instancias y los puntos de cada una.

## Cómo lo hace
- Una transformación convexa del residuo fija qué norma se minimiza: exponencial → máximo; cuadrática → varianza del estimador.
- **Pesos** por punto dentro de cada instancia, suavizados con media móvil, y **muestreo** de instancias proporcional a la suma de sus pesos (§4.3, Algoritmo 2).

## Resultados (con sección o tabla)
- Tabla 4, error L2 relativo, uniforme → adaptativo, con Adam y los mismos parámetros: burbujas (DeepONet) 7.41e-2 → 4.97e-3; Navier–Stokes (FNO) 5.13e-2 → 2.25e-2; ondas (TC-UNet) 3.69e-2 → 1.00e-2.
- Coste por iteración: +3 a +7 % (Tabla 4).
- Los autores ven subir la varianza al final con el potencial exponencial y lo atribuyen a un posible sobreajuste (§5.2, Fig. 5).
- **Instancias difíciles en optimización amortizada** (`zhang2022hardness`, Fig. 4, viajante): generar casos difíciles para el modelo actual baja el hueco cuando la distribución de test es distinta. Solo prueban ese caso.
- **En refuerzo** (`jiang2021prioritized`, Fig. 3): priorizar niveles por potencial de aprendizaje mejora el test y reduce la brecha train–test; hace falta mezclar con la antigüedad de la nota.

## Ventajas
- Barato y sin tocar la red. La mejora es mayor que 2× en los tres problemas de operadores.

## Desventajas y límites
- Entrenamiento **supervisado** con funciones fijas. No separan el efecto de pesar puntos del de muestrear instancias, ni informan de repeticiones en la Tabla 4.
- Insistir en instancias de entrenamiento difíciles puede ser memorizarlas.
- Un residuo alto no distingue «difícil y posible» de «imposible».

## Relación con nuestro proyecto
Medida propia (`reparto.py`: receta D-026/D-027, seed 1; 400 filas sanas por grupo; rejilla 32×64 de medio periodo; las mezclas usan la fórmula de la receta):

| | Entrenamiento | Validación | Mezclas |
|---|---|---|---|
| Strict aproximado | 71.8 % | 37.5 % | 31.5 % |
| Cumple ε si el objetivo es ≤ 1.25 % | 52 % | 4 % | 6 % |
| Filas con pérdida exactamente 0 | 53 % | 32 % | 26 % |
| Pérdida, percentiles 75 y 90 | 0.04 y 0.7 | 10 y 70 | 111 y 1,499 |

- **La mitad de las filas etiquetadas ya no da gradiente** (salvo el ancla). Hay cómputo que reasignar.
- **`log1p` es un regulador de dificultad.** Multiplica el gradiente de cada fila por 1/(1+L). Como L es una suma de hinges al cuadrado, el tirón va como √L/(1+L): máximo en L = 1 (exceso de ε de ~20–50 %) y 33
  veces menor en el 10 % peor de las mezclas. Equivale en signo a una inclinación negativa de `li2021tilted`, que resta peso a los casos extremos. Protege frente a mezclas imposibles, pero también
  aparta las difíciles posibles.
- Por eso **no** recomendamos priorizar por pérdida bruta: llenaría el batch de mezclas imposibles.
- Puro; el ONNX no cambia. Es ajeno a la propuesta E2 de L3 (más fronteras) y la complementa: decide **cuáles**.

## Idea accionable
Cola de fronteras nuevas priorizada por progreso: mantener 20,000 fronteras frescas (reales sin etiquetar y mezclas del mismo sentido de θ) con su última ratio ε/objetivo. Sacar el 50 % «fresh» del batch con más
probabilidad donde la ratio está entre 1 y 3, un 20 % uniforme, y renovar las resueltas. En las filas etiquetadas, bajar la frecuencia de las que llevan pérdida 0.
- **Control:** la misma reserva con muestreo uniforme, misma red, mismo tiempo de T4.
- **Coste:** 1 seed de criba + 2 (3 × ~80 min) y lo mismo para el control.
- **La descartaría:** menos de un 10 % de bajada del exceso mediano de ε en sanos de `val-full` tras la criba, o que suba entrenamiento y no validación.
