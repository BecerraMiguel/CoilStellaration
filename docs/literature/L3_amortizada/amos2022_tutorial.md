# Tutorial de optimización amortizada (Amos, 2022)

- **Referencia:** B. Amos, *Tutorial on amortized optimization*, Foundations and Trends in Machine Learning 16(5), 2023; arXiv:2202.00665 (v5). Clave `amos2022tutorial`.
- **Nivel de lectura:** §2.2 (pérdidas), §2.2.3 (suavizado) y §5.2–5.5 (límites y problemas abiertos) completas; el resto, por encima.
- **Apuestas:** apoya A2; da el argumento general contra A8 fuera del Track B; advierte sobre la precisión que pedimos.

## Qué problema resuelve
Da un marco común a los métodos que aprenden a predecir la solución de una familia de problemas `y*(x) = argmin f(y; x)`. Clasifica cada método por dos
decisiones: cuánto sabe el modelo del objetivo (totalmente amortizado o semi-amortizado) y cuánto sabe la pérdida de la solución (regresión u objetivo).

## Cómo lo hace
- **Totalmente amortizado:** la red devuelve `ŷ(x)` sin consultar `f` en inferencia. **Semi-amortizado:** la red itera usando `f` (§2.1).
- **Regresión:** `‖y* − ŷ‖²`. **Objetivo:** `E f(ŷ(x); x)` (ec. 2.9 y 2.10). El gradiente de la segunda es el del problema original, llevado a los pesos (ec. 2.11).
- La lista de ventajas y desventajas está al final de §2.2.1; la resumimos en la tabla.

| | Regresión | Objetivo |
|---|---|---|
| Necesita `y*` | sí | no |
| Soluciones no únicas | difícil | las aprende con facilidad |
| Información global | sí, la da `y*` | no: puede quedarse en óptimos locales |
| Evalúa `f` y su gradiente al entrenar | no | sí |

## Resultados (con sección o tabla)
Es un tutorial: no aporta una comparación propia. Lo útil son sus afirmaciones razonadas:
- §2.2.1 y Fig. 2.3: la pérdida L2 da el mismo valor a soluciones con objetivos muy distintos, porque ignora la curvatura de `f`.
- §2.2.1, tras la nota 2: **hipótesis** de que la pérdida por objetivo funciona mejor cuando un optimizador por gradiente resuelve el problema desde cero.
- §2.2.1: combinar ambas pérdidas «podría» ayudar sobre todo si hay pocas instancias etiquetadas. No lo demuestra.
- §2.2.3: suavizar la pérdida elimina mínimos locales malos, pero puede mover el mínimo global; propone reducir el suavizado durante el entrenamiento (nota 4).
- §5.4, limitaciones: cuando el dominio exige soluciones precisas, los métodos amortizados normalmente no igualan a los algoritmos estándar.
- §5.5, punto 4: pide medir el hueco de amortización en cada aplicación, y lo lista como problema abierto.

## Ventajas
- Vocabulario preciso: nuestro Track A es totalmente amortizado con pérdida por objetivo; los LM dentro del grafo son semi-amortizados.
- Explica por qué bajar el MSE no nos da más nota (curvatura ignorada y `y*` no única).

## Desventajas y límites
- No cuantifica cómo escala el hueco con red, datos o pasos.
- No trata restricciones duras con detalle; remite a DC3.
- La mayoría de ejemplos (VAE, refuerzo) toleran soluciones subóptimas. El nuestro no.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- La condición de la hipótesis de §2.2.1 parece cumplirse: los LM dentro del grafo llegan a ~100 % strict, así que el paisaje por instancia es benigno. Pero LM no es
  descenso por gradiente de primer orden; que **Adam** sobre las 230 salidas llegue a strict con nuestra pérdida no está medido. Es una comprobación barata (E1).
- La advertencia sobre precisión nos afecta de lleno: strict exige `v ≤ 10⁻³`. Hoy fallamos por un 85–91 %, muy lejos de ese límite, así que todavía no
  estamos en el régimen en el que esa advertencia manda.
- Puro: no cambia el grafo de inferencia.

## Idea accionable
Medir el hueco por instancia, como pide §5.5: para 200 instancias sanas falladas de validación, optimizar las 230 salidas con la misma pérdida, partiendo de la
predicción de la red, con Adam y con LM.
- **Control:** la predicción sin refinar.
- **Lectura:** si Adam llega a strict en pocos cientos de pasos, la pérdida es adecuada y el problema está en la red (datos o capacidad). Si Adam se atasca y LM no, el
  condicionamiento es parte del problema (véase `holl2021_actualizacion_fisica.md`).
- **La descarta:** nada; es un diagnóstico. No entra en el modelo.
