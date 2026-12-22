# ConFIG: dirección libre de conflicto para redes físicas (Liu, Chu y Thuerey, 2025)

- **Referencia:** Q. Liu, M. Chu, N. Thuerey. *ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks*. ICLR 2025.
  arXiv:2408.11104. Clave `liu2024config`.
- **Nivel de lectura:** secciones 1–5. Los resultados principales están en figuras; las tablas de los apéndices A.9–A.13 no se leyeron.
- **Apuestas:** afecta a la optimización de A2.

## Qué problema resuelve
Una red que resuelve una EDP (PINN) minimiza a la vez el residuo de la ecuación y las condiciones de borde e iniciales. El residuo suele dominar y tiene
muchos mínimos, y la suma puede quedarse en uno que incumple el borde.

## Cómo lo hace
Normaliza el gradiente de cada pérdida, forma una matriz con ellos y usa su pseudoinversa para obtener una dirección con producto positivo e
**igual proyección** sobre todos. La longitud crece si los gradientes coinciden y se encoge si chocan (§3.1, ecs. 2–3). Con dos
pérdidas, la dirección coincide con la de PCGrad; solo cambia la longitud (§3.2). La variante M-ConFIG actualiza un gradiente por paso y usa
momentos, con lo que cuesta menos que la suma normal (0.56 por iteración con tres pérdidas, §3.3).

## Resultados (con sección o figura)
- **Cuatro EDP, 3 seeds (figs. 4 y 6):** con dos pérdidas, ConFIG y PCGrad son los únicos que mejoran siempre a Adam, y ConFIG queda por delante de PCGrad.
  Con tres pérdidas, PCGrad gana en Burgers y Schrödinger y ConFIG en Beltrami.
- **Qué cambia (fig. 5 y texto):** baja mucho la pérdida de borde a costa de **subir un poco** el residuo de la EDP.
- **A igual tiempo de reloj (fig. 9):** M-ConFIG es el mejor en todos los casos.
- **CelebA, 40 tareas (§4.2, fig. 11):** también encabeza las dos métricas.

**Resultado en contra.** `kim2026adapters` repite ConFIG en otras condiciones: en Burgers es 19 veces peor que la red sin tratar con la mejor
de cinco tasas de aprendizaje (tabla 26). Lo atribuye a que normalizar cada gradiente borra la información de magnitud. Los dos trabajos se
contradicen y no conocemos una reproducción independiente.

**Problema añadido.** `xiao2026mismatch` (leídas §1–4.4) parte de ConFIG, que garantiza cero conflicto antes del optimizador. Tras pasar por
AdamW, entre el 15.6 y el 63.8 % de los pasos vuelven a chocar (tabla 1). Proyectar **después** del optimizador baja el error en los 10
casos, con reducciones medianas del 42 y el 62 % (§4.3).

## Ventajas
- Pensado para pérdidas físicas sobre una misma salida, el caso más parecido al nuestro.
- Con dos grupos se calcula con una fórmula cerrada (ec. 4–5).

## Desventajas y límites
- Una PINN resuelve **un** problema por entrenamiento. Nosotros entrenamos una red para 53,206 ejemplos: hay conflicto también entre ejemplos.
- Igualar proyecciones da al requisito ya cumplido tanta voz como al que falla.
- Los autores reconocen que no arregla todos los fallos de las PINN (§4.2, límites).

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Equilibrar por igual iría en contra de lo medido. La geometría ya se cumple casi siempre (incumplimientos en test del 14, 5 y 4 %) y ε falla en el 54 %.
  Si hubiera que sesgar el reparto, sería a favor del campo.
- En un batch donde ninguna instancia viola la geometría, su gradiente es cero y la normalización dividiría por casi nada. Habría que protegerlo.
- Adam con recorte de norma y β₁ variable es justo el tipo de optimizador que rompe la garantía.
- Puro y exportable: solo entrenamiento.

## Idea accionable
Solo si el perfil de gradientes (ficha de PCGrad) muestra choque persistente: una variante **asimétrica**. Se proyecta el gradiente de
geometría para que no empeore el campo, pero no al revés, y se aplica sobre el paso que sale de Adam.
- Control: la mejor suma ponderada. 3 seeds, objetivos sanos.
- Descarte: menos de 3 puntos de strict, o aumento de incumplimientos de d_CC mayor que la bajada de ε.
