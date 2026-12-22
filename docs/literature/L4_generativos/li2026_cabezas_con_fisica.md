# Veinte diseños en un pase, entrenados con física (Li et al., 2026)

- **Referencia:** Z. Li, Y.-Y. Chen, T.-F. Li y Y. Liu, *Physics-Informed Learning for Degenerate Inverse Design of Surface Acoustic Wave Resonators*, 2026 (preprint).
  arXiv:2612.12738. Clave `li2026physics`.
- **Nivel de lectura:** resumen, §I–II, §IV–VII. §III (teoría de la repetición de fase), por encima.
- **Apuestas:** es el mejor apoyo a A5 que hemos encontrado, y marca la condición que la hace funcionar.

## Qué problema resuelve
Diseñar un resonador de ondas acústicas (4 números) que reproduzca una respuesta eléctrica pedida. Hay muchos diseños distintos con casi la misma respuesta. Es un problema con la misma forma que
el nuestro: directo barato y diferenciable, inverso con varias soluciones, tolerancia exigente.

## Cómo lo hace
- **Diez cabezas generales** sobre un tronco común, con WTA cuya pérdida es el **error de la física**, no la distancia a la etiqueta (ec. 15 y 19).
- **Cada cabeza tiene asignada una zona del diseño por construcción:** cinco cubren el hueco entre 0.25 y 2 y otras cinco, tramos de 2 a 15 (§IV.A).
- **Diez diseños más** de un segundo decodificador que trabaja en las diez ventanas mejor puntuadas por un clasificador. En total, K = 20 por pase.
- Las etiquetas solo guían lo que la física fija; lo que es libre no se penaliza.
- **Al final se verifican los 20 con el modelo físico** y vale cualquiera que cumpla (§IV.C).

## Resultados (con sección o tabla)
- Al menos un diseño válido en el **96.7 ± 0.2 %** de 2,000 objetivos, frente a 69.0 ± 5.2 % de una red de mezcla de gaussianas (Tabla II).
- Una sola cabeza: 44.7 %. La misma con 20 desplazamientos enumerados: 53.4 %. Red completa: 95.0 % (Tabla III, conjunto de desarrollo y mitad de épocas).
- Supervisar con la etiqueta absoluta en vez de la periódica baja de 95.0 a 71.4 % (Tabla III).
- En los objetivos resueltos son válidos 11 de 20 de media, en 8 ramas distintas (§V.B).
- Refinar los 20 con Adam sube de 95.0 a 97.3 % con 50 pasos por diseño (§V.E).
- Coste: 1.1 ms en un hilo de CPU para los 20, sin la verificación (§V.E).

## Ventajas
- Muestra que WTA **con pérdida física** funciona, y por mucho, cuando los modos son conocidos.
- Evita las cabezas muertas con estructura, sin depender solo del calendario.

## Desventajas y límites
- **El 96.7 % es de oráculo con física.** No informan del acierto quedándose con un diseño sin verificar.
- Diseño de 4 números con ramas conocidas por teoría. El nuestro tiene 230 y no conocemos las ramas.
- El control de una cabeza tiene que cubrir todo el rango con una función continua; parte de la ventaja viene de ahí.
- Preprint reciente, sin revisión por pares que sepamos.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Cuenta con sus cifras:** 11 de 20 válidos en el 96.7 % resuelto equivale a un 53 % eligiendo al azar. La mejora sobre una cabeza (44.7 %, en otro conjunto y con menos épocas) sería
  de unos 8 puntos, no de 50. El resto lo pone el verificador, que en nuestro caso sería híbrido.
- **Diferencia clave con nosotros:** sus candidatos cumplen a menudo. Nuestra red acierta o falla en bloque: en el 64 % de los sanos de validación no acierta ninguna de 6 seeds.
- Una partición análoga exigiría saber qué distingue nuestros modos (por ejemplo, tamaño medio de bobina o colocación toroidal). No está medido; E1 de la síntesis empieza por ahí.
- Puro si se sustituye la verificación por un selector aprendido.

## Idea accionable
Si E1 encuentra modos reconocibles, asignar a cada cabeza una zona en vez de confiar solo en la temperatura.
- **Control:** las mismas cabezas sin zonas asignadas.
- **La descartaría:** que los modos no se separen con ninguna variable simple de la geometría.
