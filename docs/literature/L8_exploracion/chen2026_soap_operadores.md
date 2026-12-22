# SOAP en operadores entrenados solo con física (Chen et al., 2026)

- **Referencia:** N. Chen, C. Cui, A. Chen, S. Wang y R. Ma, *On the training of physics-informed neural operators for solving parametric partial differential equations*, 2026 (preprint). arXiv:2606.06164. Clave `chen2026training`.
- **Nivel de lectura:** §1, §3.3–3.4, §4 (cabecera), §4.6 y apéndices D, F y H. Contexto: `wang2025gradient` (resumen, §5–6, Tablas 1, 3 y 7) y `vyas2024soap` (solo resumen).
- **Apuestas:** A2 (cómo se optimiza). Conecta con `even full`, ya probado.

## Qué problema resuelve
Entrenar una red sobre **muchas instancias** usando solo la física. Es más cercano a nuestro caso que los PINN habituales, que resuelven una sola ecuación.

## Cómo lo hace
SOAP: Adam en la base de autovectores de los segundos momentos de cada **matriz de pesos**, recalculada cada 5 pasos. Instancias nuevas en cada paso, con un arranque de 50–2,000 pasos en que se renuevan más despacio.

## Resultados (con sección o tabla)
- **SOAP frente a Adam** (Fig. 13): mejor en CViT y DeepONet; en Burgers y ondas, el error final de CViT en **test** baja más de 10 veces. Sin mejora clara en fusión de hielo; con FNO en aguas someras ambos se quedan en ~10 %.
- **Caso negativo** (apéndice H): en fusión de hielo, SOAP deja la pérdida unas 100 veces por debajo de Adam y el error **peor** (3.0 frente a 1.9 %). La pérdida premiaba una solución borrosa.
- **Física sola iguala o supera a la supervisada** en casi todo el rango de etiquetas; añadir etiquetas a la física no ayuda y a veces empeora (Fig. 14). Aplicar la física solo en los puntos de las trayectorias
  etiquetadas es lo peor: lo decisivo es muestrear entradas libres.
- En PINN de una instancia (`wang2025gradient`, Tabla 3), SOAP baja el error ~6 veces en ondas, ~2 en KdV y ~19 en Grey–Scott; Muon queda cerca en la mayoría. Tiempo total de 1.1 a 3.9 veces el de Adam (Tabla 7).

## Ventajas
- Evidencia de optimizador con pérdida física **y** generalización a instancias nuevas, en tres arquitecturas.

## Desventajas y límites
- La ablation está en curvas, sin tabla ni tiempos a igualdad de reloj. Residuos con derivadas, rígidos; el nuestro no las tiene respecto a la entrada.
- Cada paso promedia miles de puntos. Nuestro batch es de 96 filas y la mitad de las etiquetadas ya no da gradiente.

## Relación con nuestro proyecto
- **No es `even full`.** Aquello igualaba el gradiente respecto a las 230 **salidas**; SOAP trabaja en el espacio de **pesos**, capa a capa. Que `even full` fallase (1 seed, hasta el paso 38,000) resta
  probabilidad, pero no lo refuta.
- **¿Sirve si el límite es generalizar?** En parte. Medimos ~72 % de strict en filas de entrenamiento y ~32 % en mezclas frescas. En las mezclas no hay memorización posible: ahí falla el **ajuste** a la distribución
  (o son imposibles). Un optimizador mejor baja ese error, y la mitad del batch es de ese tipo. En las filas etiquetadas solo aceleraría la memorización.
- Las pérdidas con hinge no tienen el problema de la fusión de hielo: pérdida 0 implica cumplir. Pero la pérdida de las mezclas imposibles sí puede atraer al optimizador.
- Puro y sin efecto en el ONNX.

## Idea accionable
SOAP en las matrices de los bloques (768 × 768) y Adam en el resto.
- **Antes:** medir 200 pasos. Autodescomposición cada 10 pasos; si el paso cuesta más del doble (45 ms hoy), abandonar SOAP y probar Muon.
- **Control:** receta actual **a igual tiempo de T4**, con la tasa de aprendizaje de Adam también reajustada (2 valores).
- **Coste:** 3 cribas de 1 seed a 30,000 pasos (~2–3 h en total); 3 seeds completas solo si hay señal.
- **Métrica intermedia:** ε/objetivo en un conjunto fijo de mezclas no vistas y en validación.
- **La descartaría:** que a igual tiempo mejore la pérdida de entrenamiento y no la mediana de validación, o que la mejora en ella sea menor del 10 %.
