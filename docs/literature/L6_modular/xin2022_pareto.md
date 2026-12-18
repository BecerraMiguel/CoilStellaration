# ¿Ayudan los optimizadores multi-tarea? (Xin et al., 2022)

- **Referencia:** D. Xin, B. Ghorbani, A. Garg, O. Firat, J. Gilmer. *Do Current Multi-Task Optimization Methods in Deep Learning Even
  Help?* NeurIPS 2022. arXiv:2209.11379. Clave `xin2022current`.
- **Nivel de lectura:** secciones 2–5 completas; apéndices no leídos.
- **Apuestas:** apoya invertir en capacidad y ajuste dentro de A2. Cuestiona la cirugía de gradientes.

## Qué problema resuelve
Comparar métodos por la media de sus tareas mezcla dos cosas: mejorar de verdad o solo repartir de otra manera. Los autores dibujan la
**curva de compromiso** (frente de Pareto) entre tareas y miran si algún método la empuja.

## Cómo lo hace
Barren los pesos de una suma ponderada para trazar la curva. Encima colocan MGDA, GradNorm, PCGrad, IMTL y RLW, con el mismo número de pasos, el
mismo batch y búsqueda de tasa de aprendizaje. Usan traducción automática con dos idiomas, Cityscapes y CelebA.

## Resultados (con sección o tabla)
- **Traducción (§4.1, figs. 2, 4 y 5):** todos los métodos caen **sobre** la curva de la suma ponderada, tanto en entrenamiento como en test. Ninguno la mejora.
- **Figura 3:** los pesos que asignan PCGrad, MGDA, GradNorm e IMTL casi no se mueven al entrenar. En la práctica son pesos fijos.
- **Inglés→{rumano, francés} (fig. 5):** la mejor generalización la da una suma con pesos (0.3, 0.7), no un método especial.
- **Cityscapes (§4.3, fig. 8):** las soluciones de la suma forman la frontera; los métodos especiales quedan por debajo.
- **CelebA (fig. 10):** PCGrad 9.35 de error en test, pesos iguales 9.23. La búsqueda de hiperparámetros mueve mucho más que el método.
- **Ruido (fig. 6, izq.):** una búsqueda gruesa de la tasa de aprendizaje causa una desviación 6–7 veces mayor que cambiar la seed.
- **Capacidad (tabla 2, fig. 7):** gastar el tiempo extra de los gradientes por tarea en un modelo mayor (de 120 a 187 M de parámetros) sí mejora toda la curva.

## Ventajas
- Da una forma correcta de evaluar: dibujar el compromiso, no promediar.
- Cuantifica un error típico: creer que 3 seeds bastan cuando la línea base no se ha ajustado.

## Desventajas y límites
- Son tareas con salidas distintas. Con redes lineales pequeñas hay una demostración en contra: la suma ponderada **no** alcanza todos los
  puntos del frente si la red tiene menos capacidad que tareas (`hu2023revisiting`, §3). El debate sigue abierto en ese régimen.
- El barrido de pesos es caro; lo reconocen los autores (§5).

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Nuestro objetivo no es un compromiso: cada instancia tiene solución con las cuatro restricciones (pérdida cero). El frente teórico es un
  punto. Si aparece un compromiso, lo crea la **capacidad o la generalización** de la red, no la física.
- Cómo verlo con datos que ya tenemos: entre las 3 seeds, una misma instancia con menor ε **no** tiene peor d_CC, d_CP ni κ
  (correlación de rangos entre −0.04 y 0.09; `_sintesis.md` §2). No se aprecia intercambio.
- La observación de la figura 7 es la competencia real de los módulos: los mismos minutos de T4 en una red más ancha o en más pasos.
- Puro y exportable.

## Idea accionable
Presentar cualquier variante modular en el plano (% que cumple ε, % que cumple las tres geométricas), en objetivos sanos, junto a la curva de la
receta con `mu` ∈ {0, 100, 300, 1000}.
- **Éxito:** el punto queda fuera de la curva por arriba a la derecha.
- **Descarte:** cae sobre la curva. Entonces el módulo es un cambio de peso con más código.
