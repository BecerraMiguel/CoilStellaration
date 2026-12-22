# CHORD: cVAE regularizado con violaciones sobre cuerdas latentes (Cadena y Merlo, 2026)

- **Referencia:** S. A. Cadena, A. Merlo, «CHORD: Learning Latent Spaces for Constrained Stellarator Design», 2026. arXiv:2611.31486 (v1, 23 nov 2026). Preprint de Proxima, sin revisión por pares conocida. Clave `cadena2026chord`.
- **Nivel de lectura:** resumen, introducción, trabajos relacionados, Sec. 3 (método) y 5 (discusión y limitaciones); los apéndices y los resultados detallados se ojearon (no se leyó A.10 entero). Es de **etapa 1** (fronteras), no de bobinas: se ficha por la técnica de entrenamiento.
- **Apuestas:** apoya A2 (pérdida con un surrogate congelado que penaliza violaciones de restricciones) y A4 (datos «etiquetados por simulador» generados por reescalado); toca A5 (diversidad condicionada).

## Qué problema resuelve
Interpolar entre diseños factibles de stellarator sin repetir campañas caras: la interpolación directa de coeficientes de frontera viola restricciones aunque los extremos sean factibles, y un cVAE ingenuo también (resumen). Además, condicionar el decodificador con métricas objetivo puede quedar inconsistente con el diseño decodificado.

## Cómo lo hace
- **Penalización a lo largo de cuerdas latentes** (Sec. 3, Ec. 3): L = L_cVAE + λ L_chord; se muestrean pares de diseños factibles, se decodifican puntos de la recta que une sus códigos y se penaliza Σ_k [h_k(f̂(x̃(α)))]₊ medido con un **surrogate diferenciable congelado** f̂. Los gradientes pasan por decodificador y surrogate, no por el codificador; el simulador solo valida. λ crece desde 0 tras un calentamiento de reconstrucción y KL.
- **Inferencia autoconsistente** (Ec. 4): punto fijo que actualiza el vector de condicionamiento con las métricas que predice el diseño decodificado.
- **Surrogate** (Sec. 5, Apx. A.10): en 509k fronteras retenidas acierta la factibilidad en 96.8 % con RMSE de log10 QI = 0.032; un conjunto de cuatro miembros llega a 97.6 %.

## Resultados (con lugar)
- Resumen: interpolación entre familias de geometría: hasta **81 %** de factibilidad en el punto medio validada por simulador, frente a 50 % de un cVAE sin regularizar y 28 % de interpolar parámetros directamente. Las ablaciones muestran que hacen falta los dos ingredientes.
- Frente de Pareto de ConStellaration: tras un filtrado de baja fidelidad, el **93 %** de 1.2k candidatas pasa la prueba de alta fidelidad (resumen). El hueco máximo en aspect ratio baja de 1.25 a 0.51 (Sec. 5).
- Con el mismo surrogate y presupuesto, CMA-ES encuentra candidatos factibles en el latente CHORD y ninguno en el espacio de 81 parámetros; los autores avisan de que eso no separa el efecto del regularizador del de aprender un latente (Sec. 1).
- Se publican más de 600k diseños.

## Lo que no se leyó o no se pudo verificar
- Los apéndices con las tablas de ablación y los detalles del surrogate (salvo las cifras de Sec. 5); las cifras de arriba son las del resumen y la Sec. 5.
- Cómo se construyen las «reescalas etiquetadas por simulador» y las cinco campañas del frente (solo el resumen las menciona).
- Ningún resultado de CHORD se refiere a bobinas; la transferencia es de técnica, no de cifras.

## Contexto en el trabajo relacionado (Sec. 2)
- El antecedente más cercano que citan para penalizar durante el entrenamiento es COIL (VAE entrenado con soluciones factibles); CHORD añade la penalización a lo largo de la cuerda y la inferencia autoconsistente.
- Para diseño de stellarators citan QUASR y ConStellaration como fuentes de fronteras, y usan la métrica QI y las restricciones de ConStellaration (Sec. 2).

## Ventajas
Receta de pérdida con restricciones diferenciables vía surrogate, entrenada con muestras generadas, sin simulador en el bucle. Informa de ejemplo de uso de «datos etiquetados por reescalado con simulador» (A4).

## Desventajas y límites
- Declaradas (Sec. 5): sin garantía dura de factibilidad; hace falta un corpus etiquetado y un surrogate cuyo coste único puede ser grande; el surrogate puede discrepar del simulador y el generador puede explotar sus errores; en el corpus de aspect ratio fijo el split es por fila de trayectorias correlacionadas, así que la validación mide rendimiento en dominio.
- No trata bobinas; su «física» es un surrogate aprendido, no una métrica exacta como la nuestra.
- La autoconsistencia falla en el experimento de rellenado del frente (Sec. 5): su utilidad depende de la tarea.

## Relación con nuestro proyecto
(Inferencia nuestra.) Nosotros ya tenemos algo mejor que un surrogate: las cuatro métricas exactas en JAX. Lo transferible es la idea de **entrenar con puntos intermedios generados** y penalizar violaciones sobre ellos: hacemos algo parecido con el 50 % de fronteras mezcladas (interpolación en el espacio de entrada). La diferencia es que CHORD penaliza el diseño decodificado a lo largo de la cuerda, nosotros el coilset de la frontera mezclada. El punto sobre condicionamiento inconsistente es relevante: nuestros requisitos ε_max son los alcanzados por la referencia; si al mezclar fronteras se mezclan también los requisitos (aquí no verificamos cómo lo hace nuestra receta), los requisitos mezclados pueden no ser alcanzables por ninguna bobina. Puro: sí, el surrogate solo está en entrenamiento.

## Idea accionable
Medir qué fracción de las fronteras mezcladas (50 %) con sus requisitos es factible, con un optimizador de referencia sobre una muestra de unas decenas (DESC desde el warm start, solo diagnóstico, nunca en el modelo): si es baja, filtrar las mezclas por un criterio barato en lugar de usar el 50 % ciego. Control: receta actual. Se descarta si el filtro no cambia el strict en sanos en más de 3 puntos.
