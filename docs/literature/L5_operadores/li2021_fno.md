# Fourier Neural Operator (Li et al., 2021)

- **Referencia:** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar. *Fourier Neural Operator
  for Parametric Partial Differential Equations*. ICLR 2021. arXiv:2010.08895v3. Clave `li2021fourier`.
- **Nivel de lectura:** texto completo del cuerpo (§1–6); apéndices, solo lo citado en el texto.
- **Apuestas:** ninguna de A1–A8 directamente. Es la base de la idea de FNO del proyecto.

## Qué problema resuelve
Aprender el operador que lleva una función (coeficiente, condición inicial) a otra (solución de una EDP), con los mismos pesos para cualquier malla.

## Cómo lo hace
- Cada capa suma dos ramas y aplica una no linealidad (ec. 2 y 4): una rama puntual `W v(x)` y una convolución global, `F⁻¹(R · F v)`.
- `R` es una matriz compleja de canales × canales por cada modo retenido; los modos por encima de k_max se anulan.
- Elevación y proyección puntuales al principio y al final.
- Sale de un operador integral con núcleo κ(x, y, a(x), a(y)) al imponer κ(x − y) (§3–4). **La invariancia a traslaciones es una hipótesis**, razonable para
  soluciones fundamentales; se compensa con las capas puntuales y con las coordenadas como entrada.
- El paper indica que 12 modos por dimensión bastan en todas sus tareas (§4); en 2D usa 32 canales y 4 capas.

## Resultados (con sección o tabla)
- Navier–Stokes, malla 64 × 64 (tabla 1): con ν = 10⁻⁴ y N = 1000, FNO-2D con 0.41 M de parámetros da un error relativo de 0.156; U-Net (25 M) 0.205; ResNet (0.27 M) 0.287.
  Con N = 10,000 FNO-2D baja a 0.083.
- Darcy (§5.2): casi un orden de magnitud menos de error que los métodos comparados.
- **Los modos altos no se pierden del todo** (§5.5, análisis espectral): las no linealidades y la capa final los regeneran. Truncar la solución a 20 modos da ~2 % de error;
  la FNO con 12 modos, ≤ 1 %.
- Admite bordes no periódicos gracias a la rama puntual (§5.5).
- La red «NN» del paper es **puntual** (§5.1), no un MLP sobre el vector de entrada. No hay aquí una comparación que conteste nuestra pregunta.

## Ventajas
- Alcance global en una sola capa y pesos independientes de la malla.
- Encaja con un dominio doblemente periódico (θ, ζ): no hace falta relleno ni deformación.

## Desventajas y límites
- Entrada y salida deben ser funciones sobre el **mismo** dominio en malla uniforme.
- El coste en parámetros crece con canales² × modos en 2D: con 64 canales y modos |m| ≤ 8, 0 ≤ n ≤ 8, 1.25 M reales por capa (cuenta nuestra).
- Errores publicados del 1–15 %; los problemas son de predicción directa, no de diseño.
- La afirmación de que se puede entrenar en malla gruesa y usar en fina está cuestionada por trabajos posteriores (ver la ficha `bartolucci2023_aliasing.md`).

## Relación con nuestro proyecto
Inferencia nuestra:
- **Sobre los 90 coeficientes crudos no aporta nada:** la primera convolución espectral es una capa lineal por bloques sobre ellos. Solo cambia algo si entre capas hay
  no linealidades en el espacio real, es decir, si la frontera se evalúa en malla.
- **La salida no es una función sobre el toro.** Son 5 curvas y 5 corrientes; hace falta un lector (funcional o atención cruzada), y la FNO queda como codificador.
- **La traslación no es una simetría completa.** En ζ, el problema solo es invariante a medio periodo (por la simetría de stellarator); en θ, el origen y el sentido son una
  elección de parametrización. Un núcleo κ(x − y) comparte pesos entre posiciones, que es regularización útil, pero no codifica una ley exacta.
- Con ν = 10⁻⁴, pasar de 1,000 a 10,000 datos reduce el error a la mitad (tabla 1). Nuestras 5,800 fronteras no son muchos datos para un codificador de funciones.
- Puro como codificador. Se exporta con DFT como matrices fijas.

## Idea accionable
No probar una FNO «sobre los coeficientes». El experimento mínimo es el diseño P1 de la síntesis: mismo decodificador, con y sin la rama espectral, y los mismos
parámetros. Se descarta si la rama espectral no da ≥ 3 puntos de strict en sanos.
