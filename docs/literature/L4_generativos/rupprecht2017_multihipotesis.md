# Multi-hipótesis con «el ganador se lo lleva todo» (Rupprecht et al., 2017)

- **Referencia:** C. Rupprecht, I. Laina, R. DiPietro, M. Baust, F. Tombari, N. Navab y G. D. Hager, *Learning in an Uncertain World: Representing Ambiguity Through
  Multiple Hypotheses*, ICCV 2017. arXiv:1612.00197. Clave `rupprecht2017learning`.
- **Nivel de lectura:** texto completo.
- **Apuestas:** apoya el mecanismo de A5 (multi-hipótesis); cuestiona usarlo sin un selector que funcione.

## Qué problema resuelve
Si una entrada admite varias respuestas válidas, una red entrenada con error cuadrático predice su media, que puede no ser válida. Los autores quieren que cualquier red
existente dé M respuestas en un solo pase, con cualquier pérdida.

## Cómo lo hace
- **Arquitectura:** se replica la última capa M veces con inicializaciones distintas. El tronco se comparte (§3.3).
- **Pérdida:** se calcula la pérdida de cada hipótesis y solo aprende la mejor (*winner-takes-all*, WTA; ec. 11). Es como k-medias con una red: cada cabeza acaba en la media de
  las respuestas más cercanas a ella (Teorema 1).
- **Contra las cabezas muertas:** la ganadora recibe peso 1 − ε y las demás se reparten ε; en todos los experimentos ε = 0.05 (ec. 12 y §4). Además apagan hipótesis al azar con probabilidad del 1 %.

## Resultados (con sección o tabla)
- **Pose humana, con un oráculo que elige la mejor** (§4.2): 59.7 % con una salida, 60.0 % con 2, 61.2 % con 5 y 62.8 % con 10. Diez hipótesis dan 3.1 puntos *antes* de pagar el selector.
- **Predicción del fotograma siguiente** (Tabla 2): el error de la mejor hipótesis baja de 960.6 a 808.2 con 5 y a 728.5 con 10.
- En la intersección simulada (Fig. 4), tres cabezas separan las tres salidas posibles y la red simple las mezcla.
- Con ε = 0.05 quedan restos visibles de las otras opciones: la relajación tira de todas hacia la media (§4.3).
- Segmentación (§4.5): 4 cabezas con tronco compartido dan IoU 70.3 % frente a 69.1 % de cuatro redes separadas, con la cuarta parte de los parámetros.
- Las redes de mezcla de gaussianas fueron inestables en la pose de 28 números y no convergieron en el problema de imágenes (§4.2).

## Ventajas
- Cambio pequeño, agnóstico a la pérdida y casi sin parámetros nuevos.
- Es un solo pase.

## Desventajas y límites
- **No entrena ningún selector.** Las mejoras de §4.2 y de la Tabla 2 son de oráculo; los autores dejan la elección a «enfoques secundarios».
- ε cambia cabezas muertas por sesgo hacia la media.
- El teorema caracteriza el óptimo, no dice que el entrenamiento lo alcance.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- La ventaja principal del método es no promediar modos. **Nuestra pérdida física ya no promedia**: no mira la solución de referencia, solo si las cuatro métricas cumplen. Falta, pues, el
  motivo original del método.
- La «pérdida» de cada cabeza puede ser nuestra pérdida física. Entonces cada cabeza no representa un modo de los datos, sino una forma distinta de intentar cumplir.
- Coste en la ResMLP 768×6: cada cabeza extra son 769 × 230 ≈ 0.18 M parámetros sobre 7.3 M. Puro y exportable: otra capa densa y un `ArgMax` + `Gather`.
- El coste está en el entrenamiento: hay que evaluar la física K veces por ejemplo para saber quién gana.
- Con 0.05 de sesgo hacia la media, el error de las bobinas podría superar nuestra tolerancia de 0.05–0.5 mm. Aquí la relajación tiene que acabar en cero.

## Idea accionable
Cuatro cabezas desde nuestro checkpoint, con la pérdida física y relajación que termina en cero (E3 de la síntesis).
- **Control:** el mismo checkpoint, una cabeza y el mismo tiempo de T4.
- **La descartaría:** que el oráculo de las 4 cabezas no supere en 10 puntos de strict sano al control.
