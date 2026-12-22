# Entrenar contra el máximo: la norma p alta falla, el muestreo adversario no (Wang et al., 2022)

- **Referencia:** C. Wang, S. Li, D. He y L. Wang, *Is L² Physics-Informed Loss Always Suitable for Training Physics-Informed Neural Network?*, NeurIPS 2022. arXiv:2206.02016 (v5). Clave `wang2022l2`.
- **Nivel de lectura:** resumen, §6 (ablation) y apéndice H. Los teoremas se leyeron solo en su enunciado. Contexto: `akazan2025rrapinns` (resumen, §5.1 y Tabla 1).
- **Apuestas:** matiza A2 (forma de la pérdida).

## Qué problema resuelve
La métrica es un máximo y la pérdida, una media. Demuestran que en ciertas ecuaciones (Hamilton–Jacobi–Bellman) una pérdida media pequeña no garantiza una buena solución, y que con L^p y p grande sí.

## Cómo lo hace
En lugar de elevar a p, busca con ascenso de gradiente los puntos de mayor residuo y entrena ahí (K pasos interiores de tamaño η).

## Resultados (con sección o tabla)
- **Tabla 2, izquierda** (100 dimensiones, error L1 relativo): subir p directamente **empeora** mucho. L4 2.42 %, L8 53.55 %, L16 113.24 %; su método, 0.27 %. Con L2, 3.47 % (Tabla 2, centro).
- **Apéndice H**, la causa: con p grande casi ningún punto muestreado aporta y la varianza del estimador se dispara.
- Hay que aplicarlo a toda la pérdida: a un solo término, la mejora es pequeña (2.79 %).
- **CVaR** (`akazan2025rrapinns`, Tabla 1, ecuación del calor 1D): L∞ de 1.98e-2 a 8.6e-3 y cuantil 95 de 1.68e-3 a 8.3e-4. Los autores obtienen una optimización más suave con un exceso medio que con el hinge de CVaR.

## Ventajas
- Da una regla clara: si se persigue el máximo, cambiar **dónde se mira** y no el exponente.

## Desventajas y límites
- Una sola función por entrenamiento, no muchas instancias, y un dominio de 100 dimensiones donde cuesta encontrar el máximo. Nuestra superficie tiene 2 y una rejilla de 512 puntos casi la cubre.
- El ascenso interior añade K evaluaciones de la física por paso.

## Relación con nuestro proyecto
- Nuestra pérdida **ya mira la cola**: solo cuentan los puntos con ε por encima del 85 % del objetivo, al cuadrado y sumados.
- **Medida propia** (`reparto.py`, 250 fallos de ε en 400 sanos de validación). Medianas de ε/objetivo: máximo 1.80, percentil 99 1.38, percentil 90 0.85, RMS 0.52. Solo el 5.6 % de la superficie supera el objetivo.
- El pico existe, pero **quitarlo no basta**: sin el 1 % peor, el fallo típico seguiría un 38 % por encima. L5 mide además que dos tercios de la energía del error están en modos bajos (|m|, |n| ≤ 4): es un
  desajuste suave y no un pico suelto. Hay que bajar el campo en zonas enteras.
- Subir el exponente o usar un máximo duro concentraría el gradiente en 1–5 puntos de 512. Según la Tabla 2 de este artículo, es la forma que falla.
- Puro y sin efecto en el ONNX.

## Idea accionable
Probarlo una vez, barato y con poca esperanza: peso por punto ∝ exp(f/τ) normalizado por instancia dentro del hinge, con τ que haga pesar el 10 % peor el triple.
- **Control:** receta actual. **Coste:** 1 seed a 40,000 pasos (~30 min), comparado en el mismo paso con los registros existentes.
- **La descartaría:** que la mediana de max/RMS baje sin que baje la de ε/objetivo. Es lo que esperamos: nuestro pronóstico es menos de 3 puntos de strict.
