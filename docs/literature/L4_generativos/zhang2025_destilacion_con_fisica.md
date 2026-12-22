# Destilar a un paso y poner la física en la muestra final (Zhang et al., 2025)

- **Referencia:** Y. Zhang, P. Wang y D. Zou, *Physics-Informed Distillation of Diffusion Models for PDE-Constrained Generation* (PIDDM), ICML 2026. arXiv:2505.22391.
  Clave `zhang2025physics`.
- **Comparación leída en parte** (§3–5.2): G. Baldan et al., *Physics vs Distributions* (PBFM). arXiv:2506.08604. Clave `baldan2025physics`.
- **Nivel de lectura:** §1–4, limitaciones, apéndices D.2 y G (tablas); demostraciones, no.
- **Apuestas:** apoya A2 y marca la única forma razonable del A5 generativo.

## Qué problema resuelve
Durante la difusión, la red no ve la muestra final, sino una media de las posibles. Si se aplica la física a esa media se optimiza otra cosa: la física de la media no es la media de la física
(«hueco de Jensen»). Es nuestro «la media de dos bobinas válidas no es válida», dentro del modelo.

## Cómo lo hace
1. Entrena un generativo normal, sin física (el profesor).
2. Genera pares ruido → muestra con 100 pasos del profesor.
3. Entrena un alumno de **un solo paso** con dos pérdidas: parecerse a la muestra del profesor y cumplir la física en **su propia salida final** (ec. 5).
4. Opcional: en inferencia, corregir el ruido con gradientes de la física. Eso sería híbrido para nosotros.

## Resultados (con sección o tabla)
Darcy, error físico en unidades de 10⁻⁴ (Tablas 1 y 6):

| Modelo | Error físico | Evaluaciones de red |
|---|---|---|
| Profesor | 1.585 | 100 |
| Un paso, destilado sin física | 1.642 | 1 |
| **Un paso, con física en la salida** | **0.226** | 1 |
| Con corrección en inferencia | 0.148 | 80 |

- **Destilar no mejora la precisión: la hereda.** La reducción de 7 veces viene de la pérdida física.
- Se repite con tres formas de destilar: flujo rectificado 1.304 → 0.098, *distribution matching* 1.248 → 0.134, consistencia 1.373 → 0.083 (Tabla 13).
- Con física en el entrenamiento se conserva la diversidad en este problema (Tabla 7).
- El resultado depende del profesor: con uno entrenado 2,000 iteraciones el error estadístico es 0.174 y con 10,000, 0.112 (Tabla 8).
- **PBFM ve la tensión contraria:** en Darcy, apretar la física hasta 0.022 destroza la distribución (distancia 3.103 × 10⁻² frente a 0.059 sin física); su compromiso queda en 0.838 (Tabla 2).

## Ventajas
- Un paso, puro en inferencia y con física directa.
- Responde a nuestra pregunta: **sí se puede entrenar un generativo con pérdida física diferenciable de un paso.**

## Desventajas y límites
- Tres entrenamientos en cadena (profesor, pares y alumno).
- La física es un residuo cuadrático medio de una ecuación. La nuestra es un máximo, con umbral.
- El «error físico» no equivale a cumplir un requisito por muestra; no dan tasas de acierto.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- **Quítese el profesor y queda nuestra receta con ruido como entrada extra.** Nuestra red ya es un generador de un paso con física en la salida final.
- Por tanto, el generativo solo añade la diversidad entre muestras. Si no sabemos elegir entre ellas, no sirve para nuestra nota; y la medida actual (§3 de la síntesis) dice que
  hay poco que elegir.
- Nos da igual imitar la distribución de DESC. La tensión de PBFM se resuelve siempre a favor de la física, y entonces nada impide que el ruido se ignore.
- ONNX: ruidos fijos guardados como constantes; nada de generadores aleatorios en el grafo.

## Idea accionable
`bobinas = f(frontera, requisitos, z)` con K ruidos fijos y pérdida física, solo si las cabezas de E3 dan un oráculo alto (E4 de la síntesis).
- **Control:** K cabezas con los mismos parámetros. **La descartaría:** salidas casi iguales para ruidos distintos, o un oráculo no mejor que el de las cabezas.
