# Muon frente a 14 optimizadores en MLP, medido en generalización (Gorishniy et al., 2026)

- **Referencia:** Y. Gorishniy, I. Rubachev, D. Feoktistov y A. Babenko, *Benchmarking Optimizers for MLPs in Tabular Deep Learning*, 2026 (preprint). arXiv:2604.15297 (v2). Clave `gorishniy2026benchmarking`.
- **Nivel de lectura:** texto principal completo, sin apéndices. Contexto: `wang2025muon` (resumen), `richman2026optimizers` (discusión de Muon), `an2026lightweight` (Tablas 1–4).
- **Apuestas:** fuera de A1–A8.

## Qué problema resuelve
Casi todos los estudios de optimizadores miden velocidad de entrenamiento. Este mide el **test** en MLP con datos finitos, que es nuestro régimen.

## Cómo lo hace
15 optimizadores, 17 conjuntos, mismo presupuesto de búsqueda para cada uno, 10 seeds y contraste de Welch. Muon ortogonaliza la actualización de cada matriz oculta: aprende todas las direcciones a ritmo parecido.

## Resultados (con sección o tabla)
- **MLP simple** (Fig. 1 y Tabla 1): Muon gana a AdamW en 12 conjuntos, empata en 3 y pierde en 2; mejora media +0.32 %. **AdamW con EMA**: 12/4/1 y +0.66 %. **SOAP**: 7/4/6, sin ventaja clara.
- Sumando cinco arquitecturas, Muon 55/25/5 y EMA 35/35/15 (Tabla 1).
- Tiempo de búsqueda: 2.98 veces el de AdamW en el MLP, de 1.18 a 2.28 en los demás (Tabla 2).
- **En PINN** (`an2026lightweight`, Tabla 2, Gray–Scott): error L2 en u de 1.44e-1 con AdamW y 3.99e-4 con Muon. En Kuramoto–Sivashinsky 2D (Tabla 4) Muon no mejora u: 1.88e-1 frente a 1.44e-1.
- **En contra** (`richman2026optimizers`): con tasa fija de 1e-3 y una red de 4,791 parámetros, Muon queda el 15.º de 16 en el MLP. Los autores lo atribuyen a no ajustar la tasa, al tamaño y a la pérdida.
- **Colas** (`wang2025muon`, resumen): Muon aprende mejor que Adam las clases raras. Es un resultado de memoria asociativa en modelos de lenguaje.

## Ventajas
- Evalúa generalización, con seeds y con ajuste igual para todos. Muon no necesita autovectores y es más simple que SOAP.

## Desventajas y límites
- Efectos de **décimas de punto porcentual** en ruido alto. No hay ruido de etiquetas en nuestro caso, y buscamos un factor 2.
- Sin calendarios de tasa de aprendizaje y con parada temprana; nosotros usamos one-cycle.

## Relación con nuestro proyecto
- **Ya tenemos EMA**, que en el MLP simple daba tanta ganancia media como Muon o más. Parte de la mejora publicada ya está cobrada. Combinar ambos ayuda solo en algunos conjuntos (§3.2).
- Las dos fuentes se contradicen en SOAP: gana en física (`chen2026training`) y empata en tabular. Nuestro caso tiene pérdida física, así que pesa más la primera, pero la segunda avisa de que el efecto puede
  quedarse en la pérdida de entrenamiento.
- El supuesto de «colas» sería que las fronteras raras se comporten como clases raras. Es una analogía sin prueba.
- **Coste [inf.]:** 12 matrices de 768 × 768 y 5 iteraciones de ortogonalización por paso. En una T4 podría costar tanto como el paso actual de 45 ms. Hay que medirlo.
- Puro y sin efecto en el ONNX.

## Idea accionable
Es la alternativa a SOAP en el mismo experimento (X2 de la síntesis): Muon en las 12 matrices de los bloques; Adam en entrada, salida y normas.
- **Control:** receta actual a igual tiempo de T4; 2 tasas por optimizador.
- **Coste:** 2 cribas de 30,000 pasos (~1 h) antes de cualquier entrenamiento completo.
- **La descartaría:** igual que en SOAP; y además, si gana solo con más tiempo de reloj, no cuenta.
