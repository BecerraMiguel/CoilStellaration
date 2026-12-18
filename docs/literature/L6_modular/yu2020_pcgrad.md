# PCGrad: cirugía de gradientes (Yu et al., 2020)

- **Referencia:** T. Yu, S. Kumar, A. Gupta, S. Levine, K. Hausman, C. Finn. *Gradient Surgery for Multi-Task Learning*. NeurIPS 2020.
  arXiv:2001.06782. Clave `yu2020gradient`.
- **Nivel de lectura:** secciones 1–6 completas; apéndices no leídos.
- **Apuestas:** afecta a cómo se entrena A2. No apoya ni cuestiona las demás.

## Qué problema resuelve
Varias tareas comparten pesos y sus gradientes pueden apuntar en direcciones opuestas. El paper sostiene que eso solo hace daño cuando
coinciden tres cosas (§2.2, la «tríada»): coseno negativo entre gradientes, magnitudes muy distintas y curvatura alta de la pérdida.
Advierte expresamente que **un conflicto por sí solo no es perjudicial**: promediar gradientes ya es la dirección correcta de la suma.

## Cómo lo hace
Para cada par de tareas, si g_i · g_j < 0, se resta a g_i su componente sobre g_j (Algoritmo 1). Se recorren las demás tareas en orden
aleatorio y se suman los gradientes corregidos. El resultado se pasa al optimizador habitual (Adam). Si no hay conflicto, no cambia nada.
No añade hiperparámetros. Exige un gradiente por tarea.

## Resultados (con sección o tabla)
- **Teorema 1 (dos tareas, convexo):** converge al óptimo o a un punto donde los dos gradientes son exactamente opuestos. Ese segundo caso
  puede no ser óptimo.
- **Teorema 2:** un paso de PCGrad mejora al paso normal si el conflicto es suficiente, las magnitudes difieren, la curvatura es alta y el
  paso es grande. Fuera de esas condiciones no promete nada.
- **CIFAR-100 (tabla 2):** 71 % frente a 67.7 % de redes independientes. Una red con enrutamiento (routing) saca 74.7 %, y la misma con PCGrad, 77.5 %.
- **CelebA (tabla 3):** error 8.69 frente a 8.95 de MGDA. La tabla no incluye la suma simple de pérdidas.
- **NYUv2 (tabla 1):** la arquitectura MTAN con PCGrad gana en 8 de 9 columnas.
- **Refuerzo multi-tarea (§5.2, figura 3):** resuelve las 10 tareas de MT10. La política única y la multi-cabeza no aprenden la mitad de las habilidades.
- **Figura 4:** la tríada se mide en las 100 primeras iteraciones de dos tareas de refuerzo, no en regresión supervisada.

## Ventajas
- Simple y sin hiperparámetros nuevos. No cambia el grafo de inferencia.
- Da un diagnóstico barato: coseno y cociente de normas entre gradientes.

## Desventajas y límites
- Las comparaciones no informan de una búsqueda de pesos fijos. Ahí entran las críticas de Kurin y Xin (fichas aparte).
- La garantía es sobre el gradiente, no sobre el paso que se aplica. Con Adam el conflicto puede reaparecer: con AdamW, entre el 15.6 y el 63.8 % de los
  pasos vuelven a chocar tras partir de una dirección libre de conflicto (`xiao2026mismatch`, tabla 1, con ConFIG como cirugía).
- Puede pararse en puntos que no minimizan la suma (Kurin, corolario 2).

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Nuestros requisitos no son tareas con salidas distintas. Son pérdidas sobre **la misma** salida de 230 números, y cada instancia admite
  cumplir las cuatro a la vez. Es otro régimen que CelebA o Meta-World.
- El choque útil sería entre el gradiente de campo y el de geometría **en los pesos**. A la salida de la red, en el 80 % de las instancias
  que solo fallan ε, las penalizaciones geométricas están apagadas y su gradiente vale cero (análisis propio, `_sintesis.md` §2). En esas
  filas no hay nada que proyectar.
- El choque que queda es entre instancias: la geometría de unas contra el campo de otras en el mismo batch.
- Puro y exportable: solo cambia el entrenamiento. Coste extra: un segundo paso hacia atrás por la red, pequeño frente a Biot–Savart (no medido).

## Idea accionable
Antes de entrenar con PCGrad, medir en un checkpoint existente (unos 10 min de T4, estimado) el coseno y el cociente de normas entre ∇campo y
∇geometría respecto a los pesos, y **como control** el coseno entre dos mitades del batch con la misma pérdida.
- **Seguir** si el coseno campo–geometría es claramente más negativo que el del control y la norma de uno supera varias veces la del otro.
- **Descartar** si ambos cosenos se parecen: el «conflicto» sería el ruido normal entre ejemplos.
- Si se sigue: dos grupos (campo, geometría), 3 seeds, frente a la receta con el peso `mu` reajustado, no frente a la receta sin ajustar.
