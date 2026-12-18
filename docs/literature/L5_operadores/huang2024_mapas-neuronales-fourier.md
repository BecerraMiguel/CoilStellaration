# Fourier Neural Mappings: ¿entrada como vector o como función? (Huang et al., 2024)

- **Referencia:** Daniel Zhengyu Huang, Nicholas H. Nelsen, Margaret Trautner. *An operator learning perspective on parameter-to-observable maps*.
  Foundations of Data Science, 2025 (preprint de 2024). arXiv:2402.06031v2. Clave `huang2024operator`.
- **Nivel de lectura:** texto completo de §1, §2, §5 y §6, con las figuras 5, 8 y 10; teoremas de §3–4 solo en su enunciado. Los apéndices de demostraciones, no.
- **Apuestas:** apoya cambiar la representación de la entrada (no está en A1–A8). Apoya poco A6.

## Qué problema resuelve
Muchos problemas reales tienen entrada o salida de dimensión finita (parámetros de una forma, una cantidad de interés), y una FNO mapea funciones a funciones.
El paper extiende la FNO a vectores y pregunta qué es más eficiente en datos: trabajar con el vector o con la función que ese vector describe.
Es el paper más cercano a nuestra pregunta: «¿qué gana una FNO si la entrada son 90 coeficientes?».

## Cómo lo hace
- Dos capas nuevas (§2.2): un funcional lineal en Fourier `G` (función → vector: integra contra un núcleo aprendido) y un decodificador `D` (vector → función).
- Cuatro variantes: F2F, F2V, V2F y V2V, según entrada y salida sean función (F) o vector (V). Se comparan con una red densa (NN) sobre el vector.
- En F2V añaden una media espacial de una red puntual, para no perder las frecuencias que `G` trunca (§5).
- Teoría (§4): solo para funcionales lineales; con cantidades de interés suaves, predecir el campo completo necesita menos datos que ir directo a la cantidad.

## Resultados (con sección o tabla)
- **Advección–difusión (§5.1, fig. 5).** Entrada: campo de velocidad dado por d coeficientes KL, o sea, una síntesis **lineal**, como la nuestra. N hasta 10⁴.
  Con d = 20 y N = 10⁴, leído del gráfico: F2V ≈ 1 × 10⁻³, NN ≈ 3.5 × 10⁻³ (unas 3 veces peor). Con d = 1000 la brecha es de casi un orden de magnitud.
  FNM: 12 modos por dimensión y 32 canales. NN: 3 capas de 2048.
- **Perfil alar (§5.2, fig. 8).** Entrada de 7 parámetros de forma. Con N = 2000: F2F ≈ 2.2 %, F2V ≈ 2.5 %, V2V ≈ 4 %, NN ≈ 5.5 %. La versión 1D, solo sobre la superficie
  del perfil, gana a la 2D en todos los tamaños.
- **Homogeneización (§5.3, fig. 10).** 25 parámetros. NN y V2V se estancan en torno al 10 % de error; F2V baja a menos de 10⁻². Aquí el paso de parámetros a función
  (teselación de Voronoi) es muy no lineal, al contrario que en nuestro caso.
- Influye más el espacio de entrada que el de salida (§5.1).
- **Matiz de los autores:** en §5.1 alimentan la red con coeficientes blanqueados e i.i.d. Sospechan que la brecha se reduciría con los coeficientes ponderados
  por su amplitud, porque la red recuperaría el orden y el decaimiento de los modos. No lo prueban.
- Dejan abierto si V2V (latente funcional con entrada vectorial) mejora a una red normal (§6).

## Ventajas
- Comparación directa, con 5 repeticiones y curvas de error frente a N, en el régimen de 10³–10⁴ datos.
- F2V es justo la forma que necesitamos: frontera como función → vector de bobinas.

## Desventajas y límites
- **No iguala parámetros** entre FNM y NN, salvo una regla de «modos × ancho» en §5.3. La NN de referencia es una red densa sin residuos ni normalización; nuestra ResMLP es más fuerte.
- Entrenan con regresión, sin pérdida física y sin multimodalidad.
- Los errores son relativos medios; nosotros necesitamos un máximo sobre la superficie.
- La teoría no cubre el caso no lineal.

## Relación con nuestro proyecto
Inferencia nuestra:
- Nuestra síntesis coeficientes → (R, Z) en malla es lineal: la primera capa del MLP ya puede calcularla. **No hay información nueva**, solo un sesgo inductivo. El
  caso comparable es d = 20 de §5.1 (factor ~3 en MSE), no el de Voronoi.
- Nuestra receta hace lo que los autores señalan como desventaja del vector: **estandariza cada coeficiente por separado** (`predictor.features`, modo `standard`).
  Un coeficiente con desviación de 0.5 mm pesa en la entrada como uno de 15 cm. Se puede probar sin FNO.
- En el eje de fronteras tenemos N ≈ 5,800 reales (más las mezcladas): estamos en su rango.
- Puro: evaluar la frontera en malla es geometría de la entrada, no evalúa el campo. Exportable: síntesis y DFT son multiplicaciones por matrices fijas.

## Idea accionable
Misma ResMLP, mismos parámetros, tres entradas: (a) la actual; (b) coeficientes con una escala única por orden de modo; (c) frontera en malla con normales y área
filtradas. Es el experimento E1 de la síntesis. La descarta que (b) y (c) queden dentro de ±3 puntos de strict en sanos: entonces la representación no limita, y
una FNO como codificador tampoco tiene motivo para ayudar.
