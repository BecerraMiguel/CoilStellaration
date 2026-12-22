# Redes por etapas sobre el residuo (Wang y Lai, 2023)

- **Referencia:** Y. Wang, C.-Y. Lai. *Multi-stage Neural Networks: Function Approximator of Machine Precision*. 2023. arXiv:2307.08934.
  Clave `wang2023multistage`.
- **Nivel de lectura:** secciones 1–2, 3.1–3.2, 4 y 5, y el texto de la fig. 12. La extracción de texto perdió parte de las fórmulas; no se usan aquí.
- **Apuestas:** roza A6 (residuo sobre plantilla) y la cadena de módulos. No es A8: no evalúa física en inferencia.

## Qué problema resuelve
Al ajustar una función, el error de una red se estanca pronto y agrandarla no lo arregla. Los autores lo atribuyen a que el residuo es pequeño y de alta
frecuencia, justo lo que peor aprende una red inicializada como siempre.

## Cómo lo hace
1. Entrenar una red u₀ hasta que se estanque y congelarla.
2. Calcular el residuo e₁ en los puntos de entrenamiento, su tamaño ε₁ y su frecuencia dominante.
3. Entrenar una segunda red sobre e₁/ε₁, con la primera capa escalada a esa frecuencia.
4. Predecir con la suma u₀ + ε₁·u₁. Repetir.

En inferencia solo se suman redes. No se vuelve a medir el residuo.

## Resultados (con sección o figura)
- **Regresión 1D (§2.3, fig. 1):** la pérdida baja de ~1e-8 a ~1e-14 con dos redes de 20 neuronas por capa (unos 2,400 pesos), menos que la red única de 30.
- **Ecuaciones con tres etapas (fig. 12):** unos 20 órdenes de magnitud menos de pérdida que una red única con un número de pesos parecido.
- **Importa el escalado (fig. 8):** sin ajustar tamaño y frecuencia, la etapa siguiente no converge bien.
- **Reparto de errores de distinto origen (§4, fig. 14):** con dos fuentes de error, una red no basta; usan **dos redes**, una por fuente, y baja otros tres órdenes.
- **Límite que reconocen (§5):** en 2D converge más despacio que en 1D y esperan que empeore con la dimensión. Presentan el método como prueba de concepto.

**Trabajo afín** (`howard2023stacked`, leídos el planteamiento y el ejemplo del péndulo): redes físicas en cadena, donde cada una recibe la salida de la anterior. En un
péndulo, diez niveles dan un error diez veces menor que la mejor red única con el 61 % de sus parámetros.

## Ventajas
- Es la evidencia más clara de que **dividir en etapas supera a una red única con los mismos parámetros**.
- Es puro: todo el trabajo con el residuo ocurre al entrenar.

## Desventajas y límites
- Son funciones de 1 o 2 variables, sin ruido y con respuesta única. Importa el error en los puntos de entrenamiento, no la generalización a casos nuevos.
- La mejora viene de escalar residuos, no de repartir requisitos.

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Nuestra entrada tiene 85 números útiles y la salida no es única. Además, sin mezclar fronteras la pérdida de entrenamiento siguió bajando y strict no
  subió. El cuello parece la generalización, que este método no aborda.
- La segunda etapa necesita un objetivo: allí es el residuo. Aquí no hay coilset «correcto»; el equivalente es seguir bajando la pérdida física con la primera etapa congelada.
- Lo aprovechable: salida del segundo módulo **escalada a correcciones pequeñas** (milímetros) e inicializada a cero. La tolerancia que separa S ≈ 0.9 de
  strict es de ese orden (1.5 mm frente a 0.05–0.5 mm).
- Ojo con la palabra «corregir»: sin física en inferencia, el segundo módulo no ve el error de esa instancia. Solo puede predecir el error típico para una entrada así.
- Puro y exportable.

## Idea accionable
Prueba de etapas **sin módulos por requisito**: congelar la red de la receta y entrenar una segunda red que lee la entrada y c₀ y emite una corrección escalada, con la pérdida completa.
- Control obligatorio: seguir entrenando la red original los mismos pasos, reiniciando el calendario de la tasa de aprendizaje.
- Descarte: no supera en 3 puntos al control. Entonces lo que ayudaba era entrenar más.
