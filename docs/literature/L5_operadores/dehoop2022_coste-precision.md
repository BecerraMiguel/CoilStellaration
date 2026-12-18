# Coste frente a precisión: PCA-Net, DeepONet, PARA-Net y FNO (de Hoop et al., 2022)

- **Referencia:** Maarten V. de Hoop, Daniel Zhengyu Huang, Elizabeth Qian, Andrew M. Stuart. *The Cost-Accuracy Trade-Off In Operator Learning With Neural Networks*. Journal of Machine Learning, 2022.
  arXiv:2203.13181v3. Clave `dehoop2022cost`.
- **Nivel de lectura:** §1, §3.5, §4.1, §4.3 y §5 completas; apéndice B. De las figuras, solo lo que describe el texto.
- **Apuestas:** ninguna de A1–A8.

## Qué problema resuelve
Comparar operadores neuronales con el mismo protocolo, variando a la vez número de datos y tamaño de red. Es la comparación más cercana a la pregunta «a igualdad de parámetros, ¿cuál gana?».

## Cómo lo hace
- Cuatro problemas: Navier–Stokes, Helmholtz, mecánica estructural y advección 1D.
- **PCA-Net** = proyectar la entrada en sus componentes principales, un MLP sobre esos coeficientes, y reconstruir. DeepONet, con la misma rama de entrada y base de salida aprendida. PARA-Net, un MLP que recibe
  además la coordenada de salida. FNO de 3 capas con 12 modos por dimensión.
- Entre 312 y 20,000 datos. Anchuras de 16 a 512 (MLP) y de 2 a 32 canales (FNO).

## Resultados (con sección o tabla)
- La FNO suele dar el menor error para un número de datos dado (§4.3.1) y en los cuatro problemas (§4.3.3).
- **Con menos parámetros** (tabla B.1): la mayor FNO tiene 0.45 M en 2D; la mayor PCA-Net, 1.6–1.7 M; la mayor DeepONet, 3.2–3.3 M. Su fórmula cuenta cada peso complejo
  como uno (apéndice B.1), así que en números reales la FNO ronda 0.9 M.
- En coste de evaluación la FNO es más cara en 2D. Los autores dicen que **no pueden concluir** cuál es mejor en general, porque ocupan zonas distintas del eje de coste (§4.3.3), y esperan que dependa del problema (§5).
- En mecánica estructural (salida con discontinuidades), FNO, PCA-Net y DeepONet mejoran poco con más datos (§4.3.1).
- PCA-Net da errores similares o menores que DeepONet (§5).

## Ventajas
- Protocolo único y barrido completo de datos y tamaño. PCA-Net es, en la práctica, «un MLP sobre los coeficientes de la función de entrada»: el equivalente de nuestra ResMLP.

## Desventajas y límites
- Todas las salidas son **campos**. Parte de la ventaja de la FNO viene de representar la salida, que es lo que nosotros no tenemos.
- MLP sencillos (3 capas, ReLU, sin residuos) y un solo esquema de optimización, como reconocen los autores.
- No llega a 50,000 datos.

## Otras comparaciones consultadas
- **Lu et al. 2021** (`lu2022comprehensive`, 16 problemas): DeepONet y FNO rinden parecido en la mayoría, con las extensiones adecuadas (§6). La FNO falló con solo un 0.1 % de ruido en la
  entrada en un problema de inestabilidades (§5.4, fig. 7C).
- **Shukla et al. 2023** (`shukla2023deep`, perfiles NACA): DeepONet con **2 parámetros** de forma o con 30 puntos de control da errores parecidos (0.43–0.69 % y 0.46–0.62 %, tabla 3).
  Es el contraejemplo de `huang2024_mapas-neuronales-fourier.md`: con un espacio de formas de 2 parámetros, la representación no importó.
- **Westermann et al. 2026** (`westermann2026performance`, **solo resumen**): ningún método gana siempre. Con entradas de decaimiento espectral rápido (s ≥ 2) convienen los polinomios; la FNO destaca
  con entradas **rugosas** (s ≤ 1). Nuestras fronteras son suaves: amplitud ×1/3.5 por modo (`01_eda.md` §A5).

## Relación con nuestro proyecto
Inferencia nuestra:
- No hay evidencia publicada de FNO frente a una ResMLP fuerte, a igualdad de parámetros, con 50,000–150,000 datos y salida vectorial. **La pregunta 3 no está contestada en la literatura.**
- La ventaja conocida de la FNO (pocos datos, entradas rugosas, salida en forma de campo) coincide mal con nuestro caso: entrada suave de ~85 números y salida vectorial.
- Sí coincide en un punto: solo hay ~5,800 fronteras distintas, aunque haya 50,000 filas.
- DeepONet no resuelve nada aquí: su tronco sirve para consultar la salida en puntos arbitrarios. Una «rama frontera + tronco t» que dé la curva x(t) es lo mismo que predecir 15 coeficientes.

## Idea accionable
Al comparar, barrer tamaño y no solo arquitectura: si la ResMLP de 7.3 M ya está saturada (probar 3.5 M), la pregunta de los parámetros pierde interés y queda solo la del sesgo inductivo.
Se descarta la FNO si, a igual tamaño y con 3 seeds, no supera a la ResMLP en ≥ 3 puntos de strict en sanos.
