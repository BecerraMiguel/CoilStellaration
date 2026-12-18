# En defensa de la suma simple de pérdidas (Kurin et al., 2022)

- **Referencia:** V. Kurin, A. De Palma, I. Kostrikov, S. Whiteson, M. P. Kumar. *In Defense of the Unitary Scalarization for Deep
  Multi-Task Learning*. NeurIPS 2022. arXiv:2201.04122. Clave `kurin2022defense`.
- **Nivel de lectura:** secciones 1–5.2 completas; apéndices no leídos.
- **Apuestas:** apoya A2 tal como está (una suma de pérdidas). Cuestiona añadir cirugía de gradientes.

## Qué problema resuelve
Muchos trabajos proponen optimizadores especiales para varias tareas y dicen superar a la suma simple. Los autores preguntan si esa
ventaja sobrevive cuando la suma simple recibe la misma regularización y las mismas técnicas de estabilización.

## Cómo lo hace
Comparan en un mismo código la suma con pesos unitarios con MGDA, IMTL, GradDrop, PCGrad y dos versiones de pesos aleatorios (RLW).
Eligen el modelo con validación y publican la nota de test. Señalan que varios trabajos previos publicaban la de validación (§4.1).

## Resultados (con sección o tabla)
- **Multi-MNIST (fig. 1, 10 repeticiones), CelebA (fig. 2, 3) y Cityscapes (fig. 3, 3):** ningún método supera con claridad a la suma;
  los intervalos del 95 % se solapan.
- **Refuerzo, MT10 y MT50 (fig. 4, 10 repeticiones):** igual. Con la recompensa bien normalizada, la suma empata con PCGrad. Contradice a Yu et al.
- **Coste (§4.1.2 y 4.2):** PCGrad tarda unas 35 veces más en CelebA (40 tareas) y un 30 % más en Cityscapes. En MT50, más de una semana frente a unas 15 h.
- **Cityscapes (§4.1.3):** la conclusión se mantiene con una pérdida unas 10 veces menor que la otra.
- **Ablation (§5.1, fig. 5):** sin regularización, los métodos especiales retrasan el sobreajuste como lo haría una penalización L2.
- **Proposición 3:** PCGrad equivale a reescalar las pérdidas con pesos que cambian en cada paso y son aleatorios si hay más de dos tareas.
- **Corolario 2:** con dos tareas, PCGrad se para donde los gradientes son opuestos aunque la suma siga bajando.

## Ventajas
- Comparación limpia, con varias repeticiones e intervalos.
- Explica por qué la cirugía a veces ayuda: por regularizar, no por «resolver conflictos».

## Desventajas y límites
- Tareas de visión y robótica con salidas separadas. No hay pérdidas físicas ni salidas compartidas.
- Las redes de visión del estudio llevan la pérdida de entrenamiento casi a su mínimo (§5.1). Si la nuestra no puede hacerlo, el argumento pierde fuerza.
- Tres repeticiones en CelebA y Cityscapes: no descarta diferencias pequeñas.
- No cubre CAGrad ni Nash-MTL con experimentos propios.

## Relación con nuestro proyecto
*Inferencia nuestra.*
- La receta ya es una suma con un peso (`mu = 300` para la geometría), heredado de `phanerozoic/direct`. No tenemos constancia de que se haya barrido en nuestro montaje.
- Hay un indicio directo en el mismo sentido: la opción `--even full`, que iguala el tirón de la pérdida sobre las 230 salidas, no ayudó
  (31.8 % strict frente a ~37 % a los 38,000 pasos, 1 seed; informe de la Fase 2, §6).
- El mensaje de regularización encaja con otro hecho: sin mezclar fronteras, la pérdida de entrenamiento siguió bajando y strict no
  (BITÁCORA, piloto de la receta). Ahí el límite era generalizar, no optimizar.
- Puro y exportable: no cambia el grafo.

## Idea accionable
Fijar la regla de control: **ninguna arquitectura modular ni cirugía se compara con la receta sin ajustar**, sino con la mejor de un barrido
corto de `mu` ∈ {100, 300, 1000} (1 seed cada uno en `val-full`, objetivos sanos).
- Si ese barrido mueve strict tanto como la idea modular, la explicación es el peso, no los módulos.
- Descarta la cirugía si no supera en 3 puntos a la mejor suma con 3 seeds.
