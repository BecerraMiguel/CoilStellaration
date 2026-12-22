# Entrenar hacia un paso de segundo orden (Holl, Koltun y Thuerey, 2021)

- **Referencia:** P. Holl, V. Koltun y N. Thuerey, *Scale-invariant Learning by Physics Inversion*, NeurIPS 2022. arXiv:2109.15048. Clave `holl2021scale`.
- **Nivel de lectura:** texto completo del artículo; apéndices no. Se leyeron además §1–2 del trabajo siguiente del grupo (`schnell2022half`).
- **Apuestas:** nueva variante de A2; aprovecha los LM de A8 **solo al entrenar**.

## Qué problema resuelve
Una red que se entrena a través de una simulación recibe gradientes de escalas muy distintas según la instancia y la dirección. Adam corrige escalas por peso, pero no las
direcciones acopladas de la física. El entrenamiento se frena antes de llegar a soluciones precisas.

## Cómo lo hace
1. La red predice `x₀`.
2. Un solver de orden superior (Newton, inversa analítica...) calcula un paso `U(x₀)` **para esa instancia**, partiendo de `x₀`.
3. La red se entrena con `½‖x₀ − x̃‖²`, donde `x̃ = x₀ + U(x₀)` se trata como constante (§3.2).

Como el objetivo parte de la propia predicción, cada instancia va hacia la solución más cercana y no promedia soluciones distintas (§3.1).

## Resultados (con sección o figura)
- **Problema sintético** (Fig. 5): con buen condicionamiento, Adam gana; este método tarda unas 3 veces más por iteración. Con mal condicionamiento y variables acopladas,
  Adam se degrada y este método mantiene la precisión.
- **Poisson** (Fig. 6b): 3 veces mejor que Adam en la iteración 60 y un orden de magnitud tras 5,000.
- **Calor** (Fig. 6d): 34 % más preciso en la iteración 100 y 130 % tras 10,000. Necesita amortiguar la inversión.
- **Navier–Stokes** (Fig. 7b): 5 veces mejor tras 20,000 iteraciones; iguala en 55 iteraciones a Adam con 20,000.
- En todos, la inferencia es un solo pase de la red.

## Ventajas
- No toca la arquitectura ni la inferencia: **puro**.
- Compatible con varias soluciones válidas.
- Ataca la precisión, no el margen.

## Desventajas y límites
- Los errores se miden en `x` (la solución). Los autores avisan de que la pérdida física `L` **no siempre mejora**, porque se da el mismo peso a todas las instancias (§3.6). A nosotros nos importa ε, no `x`.
- Hace falta un solver bueno y barato por paso.
- El mismo grupo muestra que Gauss–Newton sin amortiguar, aplicado a red y física juntas, satura neuronas (`schnell2022half`, §2.1).
- Objetivos de mínimos cuadrados sin restricciones de desigualdad. No hay casos con hinges.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **A favor:** LM por instancia llega a ~100 % strict, luego tenemos un `U` que funciona. Nuestra pérdida ya es suma de cuadrados (hinges), la forma natural de Gauss–Newton. La
  salida tiene 230 números: la matriz normal es de 230 × 230 y resolverla es barato. Lo caro es el jacobiano de Biot–Savart en 512 puntos.
- **En contra (1):** `even full`, que igualaba el gradiente de las salidas con un **promedio** del batch, iba peor (31.8 % frente a ~37 % de strict en el paso 38,000; 1 seed). No es lo mismo, porque
  aquí la corrección es por instancia, pero resta probabilidad a que el condicionamiento sea el freno.
- **En contra (2):** nuestros registros sugieren que en entrenamiento ε ya se cumple en la mediana. Si el problema es generalizar, optimizar mejor lo ya aprendido no basta. Podría
  ayudar en las fronteras sin etiqueta, donde la pérdida sigue alta.
- Exportable a ONNX sin cambios.

## Idea accionable
E3 de la síntesis: sustituir el gradiente de la pérdida respecto a las salidas por un paso LM amortiguado, en el espacio de salidas estandarizado, con longitud de paso acotada.
- **Control:** receta actual, misma red, **a igual tiempo de T4** además de a iguales pasos.
- **Antes:** medir el coste por paso en 100 pasos. Si supera 4 veces el actual, calcular el objetivo cada k pasos y guardarlo, como hace `kolotouros2019learning`.
- **La descartaría:** en 1 seed y a igual tiempo, no bajar la mediana de ε/objetivo en validación.
