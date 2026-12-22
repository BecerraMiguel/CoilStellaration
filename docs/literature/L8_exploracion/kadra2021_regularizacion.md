# Regularizar a fondo un MLP normal (Kadra et al., 2021)

- **Referencia:** A. Kadra, M. Lindauer, F. Hutter y J. Grabocka, *Well-tuned Simple Nets Excel on Tabular Datasets*, NeurIPS 2021. arXiv:2106.11189. Clave `kadra2021welltuned`.
- **Nivel de lectura:** resumen, §5–7, Tabla 2 y Fig. 3. Contexto: `gorishniy2024tabm` (resumen, §1 y §5 en parte).
- **Apuestas:** fuera de A1–A8.

## Qué problema resuelve
¿Los MLP pierden en datos tabulares por la arquitectura o por estar mal regularizados?

## Cómo lo hace
Busca por conjunto la mejor combinación de 13 regularizadores (decaimiento de pesos, dropout, normalización, mezclas, promedios de pesos…) sobre la misma red, en 40 conjuntos.

## Resultados (con sección o tabla)
- **Tabla 2**, ganados/perdidos/empatados del MLP regularizado: 35/5/0 frente al MLP sin regularizar, 30/8/2 frente al MLP con dropout ajustado y 26/12/2 frente a XGBoost.
- Los más elegidos (Fig. 3): la sigla SE 72.5 % (no la hemos podido resolver en lo leído), normalización por batch 62.5 % y **decaimiento de pesos 57.5 %**.
- No hay una receta única: la combinación cambia con el conjunto.
- Relacionado: en TabM (`gorishniy2024tabm`, §1), varios MLP que comparten casi todos los pesos se sobreajustan por separado y su **media** generaliza.

## Ventajas
- La comparación fija la red y cambia solo la regularización.

## Desventajas y límites
- **Solo clasificación** y como mucho 416,188 ejemplos (§7). Cada conjunto tuvo 4 días de búsqueda en 20 núcleos.
- En regresión de alta precisión, un decaimiento fuerte puede impedir ajustar. No hay evidencia en un sentido ni en otro para nuestro caso.

## Relación con nuestro proyecto
- **La receta no tiene regularización explícita.** El README de la fase habla de AdamW, pero `_adamw` en `src/coilgen/training/physics.py` encadena `optax.adam`, sin decaimiento. Quedan la mezcla de fronteras, el recorte del
  gradiente y la EMA. Conviene comprobar qué usa el código original.
- Hay señales de sobreajuste en el registro de la seed 1: entre los pasos 58,000 y 100,000 la pérdida de entrenamiento baja de 1.61 a 1.13, y strict en las 512 de validación sube solo de 40.2 a 42.0 %.
  L4 mide en la rejilla oficial 65.7 % de strict en filas de entrenamiento sanas y 31.7 % en validación; `reparto.py`, con rejilla gruesa, 71.8 y 37.5 %.
- **Promediar redes** tiene poco recorrido: L6 midió una dispersión de ln ε de 0.10 entre seeds y 0.71 entre instancias. Promediar ataca la primera. El mismo argumento limita a TabM, salvo que sus miembros se entrenen para diferir.
- Puro y sin efecto en el ONNX.

## Idea accionable
AdamW con decaimiento de 0.01 y 0.1, solo en las matrices.
- **Control:** receta actual, mismas seeds. **Coste:** 2 cribas de 1 seed; 2 seeds más de la mejor (4 × 75 min).
- **Métrica:** strict y mediana de ε/objetivo en sanos de `val-full` y, a la vez, en 400 filas de entrenamiento.
- **La descartaría:** que baje entrenamiento y validación no suba 3 puntos. Esperamos un efecto pequeño: vale la pena porque cuesta una línea.
