# Adaptadores por pérdida (Kim y N'guessan, 2026)

- **Referencia:** B. J. Kim, G. L. R. N'guessan. *Per-Loss Adapters for Gradient Conflict in Physics-Informed Neural Networks*. 2026.
  arXiv:2605.10136. Aparece en la web de NeurIPS 2026 como póster. Clave `kim2026adapters`.
- **Nivel de lectura:** secciones 1–5, apéndices B y M.4–N y tablas 1–3, 10, 17 y 25–31. Demostraciones no revisadas.
- **Apuestas:** es el antecedente más cercano a la idea modular; afecta a A2.

## Qué problema resuelve
Varias pérdidas físicas actúan sobre **una sola salida**. Los autores preguntan cuándo basta reponderar las pérdidas y cuándo conviene dar a cada
pérdida sus propios parámetros. Es nuestra pregunta, en redes que resuelven una EDP.

## Cómo lo hace
- Un tronco común y una única salida. En cada bloque residual se añade, por pérdida, un adaptador pequeño de rango 16; sus salidas se
  promedian y se suman al estado (ecs. 4–6). Sobrecoste: 15 % de parámetros y 1.3× de tiempo.
- Una penalización de ortogonalidad empuja a los adaptadores a subespacios distintos (ec. 10).
- Antes de elegir, un perfil de 1,000 pasos mide la fracción de cosenos negativos, su persistencia y el desequilibrio de normas (§2.2).
- Regla (§4.4): si la red sin tratar ya va bien o hay poco conflicto, reponderar. Si el conflicto persiste, adaptadores más reponderación.

## Resultados (con sección o tabla)
- **Más de 60 configuraciones:** el conflicto de dirección domina con 3 pérdidas en problemas directos. En los inversos con 3 pérdidas y en sistemas con 5–6
  domina la magnitud, y reponderar solo va mejor (§4.2, 4.3).
- **Control de parámetros (tabla 27, 3 seeds):** en Helmholtz, red sin tratar 1.76e-2, red más ancha con los mismos parámetros 1.20e-2,
  adaptadores solos **1.31e-2**, adaptadores con reponderación (FAMO) 3e-4. En Burgers los cuatro empatan.
- **Reponderación sola (tabla 1, 5 seeds):** FAMO sin adaptadores 1.4e-3 ± 0.6e-3 en Helmholtz, con ellos 1.1e-3 ± 0.5e-3. En
  Klein–Gordon (tabla 2), 2.5e-3 frente a 1.6e-3.
- **Adaptadores solos, donde sí ganan (tablas 1 y 2, 5 seeds):** los mejores en convección–difusión (2.64e-4 frente a 3.55e-4 de la red sin tratar) y en Allen–Cahn (1.19e-4 frente a 1.60e-4), y
  segundos en rango medio (5.4; FAMO solo, 6.4). Añadido tras la revisión en frío.
- **Tareas clásicas (tabla 17):** ninguna variante con adaptadores es la mejor en los tres conjuntos.
- **Cirugía (tablas 3 y 25):** PCGrad, CAGrad, Nash-MTL y ConFIG divergen en los problemas inversos.

## Ventajas
- Mismo planteamiento que el nuestro: varias pérdidas, una salida, módulos siempre activos y sin enrutador.
- Enfoque «primero diagnosticar», barato y reutilizable.

## Desventajas y límites
- **Lectura crítica nuestra:** con los mismos parámetros, los adaptadores solos **no** mejoran a la red ancha (1.31e-2 y 1.20e-2). El salto llega con
  la reponderación, y falta la fila decisiva: red ancha con FAMO. La tabla 1 sugiere que FAMO explica la mayor parte.
- Los adaptadores no reciben solo el gradiente de su pérdida: todas las pérdidas pasan por la salida común. El nombre «por pérdida» es una
  etiqueta, apoyada por la ortogonalidad, no una garantía.
- Los autores excluyen los operadores aprendidos, es decir, redes para muchas instancias como la nuestra (apéndice N).
- Preprint de mayo de 2026; no encontramos reproducciones.

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Es la evidencia más favorable a la especialización con la misma salida, y aun así el mérito va sobre todo al peso de las pérdidas.
- Su regla aplicada aquí: con la mayoría de las penalizaciones geométricas apagadas, esperamos poco conflicto de dirección y mucho desequilibrio. La regla recomendaría reponderar.
- Puro y exportable: los adaptadores son capas lineales.

## Idea accionable
Copiar el perfil, no la arquitectura: 1,000 pasos desde un checkpoint de la receta (paso 20,000 y paso 60,000) con dos grupos de pérdida, campo y geometría.
- fracción de cosenos negativos, persistencia, cociente de normas, y el control entre mitades del batch.
- Si la persistencia supera 0.8 y la fracción 0.05 (umbrales del paper, sin validar aquí), pasar a la cadena con prioridad. Si no, barrer pesos y cerrar.
- Si algún día se prueban adaptadores, incluir siempre la fila que falta: red ancha con la misma reponderación.
