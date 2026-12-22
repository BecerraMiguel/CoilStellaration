# Segundo orden: el beneficio depende del tamaño del batch (Abreu et al., 2025)

- **Referencia:** N. Abreu, N. Vyas, S. Kakade y D. Morwani, *The Potential of Second-Order Optimization for LLMs: A Study with Full Gauss-Newton*, 2025 (preprint, v2 de 2026). arXiv:2510.09378. Clave `abreu2025potential`.
- **Nivel de lectura:** resumen, §1, §5 y §6.1. Contexto: `mccandlish2018empirical` (§2, ecuaciones 2.9–2.12, y apéndice C).
- **Apuestas:** A2 (optimización). Cuestiona el paso Gauss–Newton o LM como remedio único (E3 de L3).

## Qué problema resuelve
¿Cuánto se pierde por usar aproximaciones baratas de la curvatura? Aplican Gauss–Newton completo como **cota superior**, sin pretender que sea práctico.

## Cómo lo hace
Resuelve en cada paso el problema linealizado con pasos interiores de Muon y búsqueda lineal. Compara con AdamW, Muon y SOAP en transformers de 45 M y 150 M de parámetros, variando el batch.

## Resultados (con sección o tabla)
- **Con batch enorme**, llega a la pérdida 3.25 en 54 pasos: 5.4 veces menos que SOAP y 16 menos que Muon (§6.1.1).
- **Con batch moderado, la ventaja desaparece**: SOAP y Gauss–Newton rinden igual hasta 4 M de tokens; la diferencia aparece por encima (§6.1.2, Fig. 2).
- La versión por capas, sin información cruzada, se acerca mucho a la completa (resumen).
- **Escala de ruido** (`mccandlish2018empirical`): tr(Σ)/|G|² predice el batch útil. **Crece a medida que baja la pérdida**, y también al bajar la tasa de aprendizaje (apéndice C).

## Ventajas
- Separa dos causas que se confunden: **ruido** del gradiente y **mal condicionamiento**. Cada una tiene un remedio distinto.

## Desventajas y límites
- Modelos de lenguaje y entropía cruzada. Cuenta pasos, no tiempo: el método completo es mucho más caro.

## Relación con nuestro proyecto
- Nuestro batch es de **96 filas**, fijo en los 100,000 pasos. Según `reparto.py`, al final el 53 % de las etiquetadas y el 26 % de las mezclas tienen pérdida 0: quedan unas **58 filas con gradiente**,
  y solo unas 15 de las 48 etiquetadas con pérdida mayor que 0.01.
- La meseta desde el paso 60,000 coincide con tres cosas: tasa hacia cero, batch útil menguante y train ya resuelto. Los datos actuales no las separan.
- **Predicción de la teoría:** si el ruido domina, SOAP, Muon o LM darán poco con batch 96, y subir el batch al final dará algo. Si domina el condicionamiento, al revés.
- Ninguna de las dos cosas crea información sobre fronteras nuevas. Ayudan a validación solo en la medida en que el batch sea fresco.
- Puro y sin efecto en el ONNX.

## Idea accionable
**Medir antes de elegir optimizador.** Con el checkpoint del paso 100,000 y otro intermedio, calcular el gradiente de los pesos en 32 batches de 96 y estimar tr(Σ)/|G|² por separado en filas etiquetadas y en mezclas.
- **Coste:** minutos de T4, sin entrenar.
- **Lectura:** escala de ruido ≫ 96 → probar batch creciente (96 → 384 desde el paso 50,000, a igual tiempo) antes que segundo orden. Escala ≲ 96 → SOAP o Muon primero.
- **Experimento si procede:** batch 384 en el último tercio con un tercio menos de pasos. 1 seed de criba + 2. Control a igual tiempo de T4.
- **La descartaría:** misma mediana de ε/objetivo en validación (±10 %) a igual tiempo.
